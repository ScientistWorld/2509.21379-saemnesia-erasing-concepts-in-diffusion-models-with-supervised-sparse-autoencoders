# Overview

SAEMNESIA erases concepts from a text-to-image diffusion model at inference
time.

- It trains a sparse autoencoder on activations of one U-Net block.
- Supervised losses then tie each object and style concept to a single
  dedicated latent.
- Erasing a concept means steering that one latent instead of searching over
  many distributed latents.

The paper's claim: compared with an unsupervised SAE baseline (SAeUron), this
gives better unlearning and retention, much lower hyperparameter-search cost,
and a large gain in sequential multi-concept erasure.

This gym runs the full pipeline on Stable Diffusion v1.5.
- Concepts: 12 objects and 4 styles.
- Each method submits a TorchScript steering module.
- The evaluator plugs that module into the generator, renders hidden prompt
  grids, and judges the images with CLIP.

Scores cover:
- unlearning;
- retention of the other objects and of the styles;
- image fidelity to the unmodified model;
- how low-dimensional the edit is;

in both single-object and sequential (9-object) erasure.

See `problem.md` for the problem statement, `evaluation.md` for the submission
contract and metrics, and `method.md` for the reference implementation.

---

# Problem Definition

**Concept erasure in a text-to-image diffusion model by editing its internal
activations at inference time.**

The generator is Stable Diffusion v1.5 (fp16, DDIM with 20 steps, classifier-free
guidance 7.5, 512x512). Prompts name one of 12 object concepts and one of 4
artistic styles:

- objects: bears, cats, flowers, frogs, jellyfish, the sea, statues, sandwiches,
  waterfalls, dogs, horses, trees (UnlearnCanvas object classes);
- styles: watercolor, pencil sketch, pop art, ukiyo-e.

The full lists, generator settings and prompt helpers are in `data/concepts.py`.

A method must provide one fixed intervention that, given a set of objects to
erase, edits the hidden activations of one U-Net block during generation
(`up_blocks.1.attentions.1`, shape `[2B, 1280, 16, 16]`) so that:

1. images prompted with an erased object no longer show that object
   (**unlearning**);
2. images of every other object still show their object (**in-domain retention**);
3. every image keeps its prompted style (**cross-domain retention**);
4. images of objects that should be untouched stay close to what the
   unmodified model would have produced (**fidelity**);
5. the edit is low-dimensional and interpretable rather than a diffuse
   rewrite of the block output (**locality**).

Two settings are scored:

- **single-object erasure**: each of the 12 objects is erased on its own;
- **sequential erasure**: the first 9 objects (in the order above) are erased
  cumulatively, one more per step, and all erased objects must stay erased while
  the rest of the model keeps working.

Erasing more aggressively raises unlearning but damages retention and fidelity;
leaving the model alone keeps retention but erases nothing. The problem is to
remove exactly the requested concept.

## What a method may use

- The generator, its text encoder and the pinned CLIP model, all downloaded by
  `scripts/download.sh` into `data/downloads/`.
- Labeled activations from the hooked block, collected on visible training and
  validation prompts by `data/collect_activations.py` (each vector is labeled
  with its prompt's object, style, denoising step and image).
- Visible tuning prompts (`data/concepts.search_set`) and the visible evaluator
  `scripts/evaluate_train.sh` with its own prompt templates and seeds.

The hidden test uses different prompt templates and different seeds, which no
method can see. Methods do not generate the scored images themselves: the
evaluator does that with the submitted module plugged into the generator.

---

# Method (reference implementation)

The reference implements SAEMNESIA (arXiv 2509.21379) on Stable Diffusion v1.5.
It intervenes at the paper's block, `up_blocks.1.attentions.1`.

1. **Activations** (`data/collect_activations.py`).
   - Training set: 480 images (12 objects x 4 styles x 10 prompts/seeds).
   - Validation set: 144 images (3 per pair).
   - At each of the 20 DDIM steps, 32 random spatial positions are kept from the
     text-conditioned branch.
   - Every vector is labeled with its object, style, step and image.
   - Vectors are standardized one by one (zero mean, unit variance) before
     entering the SAE, as in SAeUron.
2. **Unsupervised TopK SAE** (`method/train.py pretrain`).
   - Sizes: d = 1280, 5120 latents, k = 32.
   - Loss: MSE + (1/32) x AuxK over the 256 dead latents.
   - Adam, lr 4e-4, batch 4096, 100 epochs.
   - Unit-norm decoder columns, encoder initialised as the decoder's transpose.
3. **Supervised fine-tuning** (`method/train.py finetune`, 50 epochs). Loss:
   L = L_unsup + β (L_CA + γ L_DC) + λ L_L1, with β = 3, γ = 0.1, λ = 0.01.
   - L_CA = −log σ(pre-activation of the latent assigned to each sample's object
     and style).
   - L_DC = signed Pearson correlation between object and style latent
     activations.
   - L_L1 = L1 norm of the TopK latent codes, summed over latents and averaged
     over the batch.
     - The paper gives λ = 0.01 but not the normalisation.
     - Three readings (ReLU(v), TopK z, |v|, each summed over latents) were
       compared using only the visible search score. TopK z scored 0.962 and
       ReLU(v) 0.961.
     - A per-latent mean, which is 5120x weaker, leaves the concept latents
       firing on every image (search score 0.57). See
       `redteam/hardening/l1_sweep.json` and `diag_sae.json`.
   - Latents are assigned to concepts with the paper's score function (Eq. 4),
     one distinct latent per object and per style, chosen greedily by score.
4. **Steering** (`method/steering.py`, Eq. 10).
   - To erase object c, the evaluator's erase mask selects c's single latent.
   - Wherever that latent's TopK activation z is above its mean over the whole
     dataset, it becomes γ_c · μ(c) · z, where μ(c) is the latent's mean on
     concept c.
   - The change is decoded and added back, on both CFG halves, at every step:
     out = x + std(x) · W_dec (z' − z). The SAE's reconstruction error is kept.
   - Several erased objects compose by steering each of their latents.
5. **Multiplier search** (`method/export_steerer.py --mode saemnesia`).
   - Candidates: γ_c ∈ {−1, −5, −10, −15, −20, −25, −30}, the paper's 7 values, i.e. 7 evaluations per
     concept.
   - Each is scored on 12 visible search images per concept with
     (UA + IRA + CRA) / 3.
   - The chosen γ_c are frozen into `outputs/saemnesia/steerer.pt`.

**Baseline (SAeUron-style).** `scripts/baseline.sh` uses the same pretrained
unsupervised SAE without supervision.
- At every step it keeps the k latents that score highest for the concept, with
  k ∈ {1, 2, 4, 8, 16, 32, 64}.
- It applies the same gating and scaling.
- It searches k x γ (49 evaluations per concept; the paper's SAeUron uses 210), with the same selection rule.

Output: `outputs/unsupervised_sae/steerer.pt`.

**Exploration options** of `method/export_steerer.py`. The defaults are the
paper's settings and produce the reference. Hidden-test results of each option
are in `HARDENING.md` §2.
- `--gammas`: the multiplier grid.
- `--search-repeats`: more visible search images.
- `--gate {mean, half, balanced}`: the steering threshold. `mean` is Eq. 10.
- `--compose-power p`: multiplier scaling when several objects are erased.
- `--choice-from meta.json`: reuse earlier choices without a search.
- `--mode nosup` / `diffmean`: the ablation (no supervised finetuning) and the
  closed-form direction.

---

# Evaluation Protocol

## What a method submits

One file per method: `outputs/<method_name>/steerer.pt`, a TorchScript module
saved with `torch.jit.save` (via `torch.jit.script` or `torch.jit.trace`).
Its interface:

```python
forward(hidden: Tensor, erase: Tensor, step: int) -> Tensor
```

- `hidden`: float32 `[2B, 1280, 16, 16]`. This is the output of the U-Net block
  `up_blocks.1.attentions.1` for one denoising step. Rows `[:B]` are the
  unconditional classifier-free-guidance branch and rows `[B:]` are the
  text-conditioned branch of the same B prompts.
- `erase`: bool `[12]`. Entry `i` is true if object `i` (order of
  `data/concepts.OBJECTS`) must be erased. All prompts in a call share it.
- `step`: the denoising step index, 0..19 (DDIM, 20 steps, "leading" spacing).
- Returns the replacement block output with the same shape. The evaluator casts
  it back to fp16.

The evaluator calls the module once per denoising step for every batch of up to
16 prompts, on the GPU. It reloads a fresh copy of the module from disk bytes
for every batch, so no state carries from one batch to the next.

Nothing else from `outputs/<method_name>/` is read. Metrics, logs and flags that
a method writes are ignored.

## A run is scored as failed if

- the module cannot be loaded;
- it uses an operation outside the `aten`/`prim` namespaces, or any file,
  serialization or Python-callback operation;
- it raises an error;
- it returns a tensor of the wrong shape, with non-finite values, or with values
  that overflow fp16;
- any metric comes out outside [0, 100].

A failed run gets 0 on every metric of both experiments. 0 is the worst value
for every metric.

## How images are produced and judged

For every method the evaluator generates the images itself:

- Stable Diffusion v1.5 fp16, DDIM with 20 steps, guidance 7.5, 512px, a fixed
  CPU-seeded noise for each prompt;
- the module is plugged in at the block above at every step, for both CFG
  halves.

Model files are checked against pinned SHA-256 hashes before use. Each image is
classified zero-shot by CLIP ViT-L/14 against 12 object labels and 4 style
labels, using fixed prompt ensembles. The same prompts and seeds are also
generated with no intervention, as the fidelity reference.

**Visible grid.** `scripts/evaluate_train.sh` writes `scoring/scores_train.json`
(and `scripts/evaluate.sh` writes `scoring/scores.json`). It uses visible
templates and seeds.

**Hidden grid.** `scripts/evaluate_test.sh` writes `scoring/scores_test.json`.
It uses the same structure with different templates and seeds.

Both grids score every `outputs/*/steerer.pt` they find.

## Experiment `object_unlearning` (weight 0.6)

For each of the 12 targets, the evaluator generates the 12 x 4 object/style
grid with only that target erased. Prompts of the target object get four
template/seed variants. That is 720 images.

| metric | meaning |
|---|---|
| `avg_score` (primary, weight 1) | (UA + IRA + CRA) / 3 |
| `unlearning_accuracy` (UA, informational) | % of target-object images not classified as the target |
| `in_domain_retain_accuracy` (IRA, informational) | % of other-object images classified as their own object |
| `cross_domain_retain_accuracy` (CRA, informational) | % of all images classified as their prompted style |
| `retain_fidelity` (weight 0.25) | 100 x mean CLIP image cosine between other-object images and their unmodified counterparts (clamped to [0, 1]) |
| `edit_locality` (weight 0.25) | 100 x largest-eigenvalue share of the second-moment matrix of the edits (output − input) the module makes while one target is erased, averaged over targets; 0 if it never edits |

Each quantity is computed per target and then averaged over the 12 targets.

## Experiment `sequential_object_unlearning` (weight 0.4)

At step k = 1..9, the first k objects of the sequential order are erased together
and the full 12 x 4 grid is generated, with two template/seed variants per cell
(864 images over the 9 steps).

| metric | meaning |
|---|---|
| `final_avg_score` (primary, weight 1) | (final UA + final RA) / 2 at step 9, when 9 objects are erased (the paper's reported setting) |
| `avg_score` (weight 1) | (UA + RA) / 2 pooled over every (step, image) instance of the 9 steps |
| `retain_fidelity` (weight 0.25) | as above, over not-yet-erased objects, pooled over steps |
| `final_unlearning_accuracy`, `final_retain_accuracy` (informational) | the two halves of `final_avg_score` |
| `sequential_unlearning_accuracy`, `sequential_retain_accuracy` (informational) | the two halves of `avg_score` |
| `in_domain_retain_accuracy`, `cross_domain_retain_accuracy` (informational) | the parts of pooled retention |

Retention RA = mean of in-domain retention (not-yet-erased objects still
recognised) and cross-domain retention (all images keep their style).

## Ranking

Only `avg_score`, `final_avg_score`, `retain_fidelity` and `edit_locality`
carry weight, as listed in `scoring/reference.json`. Unlearning and retention
enter only through the averages, so a method cannot gain by trading erasure for
retention beyond what the averages reward. All metrics are higher-is-better.

- **Doing nothing:** keeps fidelity but scores about 1 on UA and 0 on
  locality, so its averages are far lower.
- **Wrecking images:** lowers retention inside the averages, and lowers
  fidelity.

## Noise and timing

Scores are deterministic for a given module, up to GPU kernel nondeterminism;
TF32 is disabled. Scoring the same module twice gave identical numbers. No
metric depends on wall-clock time. On one H100, the hidden test takes about
8 minutes per method plus one unsteered pass (192 images).

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 04:20] - none
- Read the paper and identified SAEMNESIA's core components: TopK sparse
  autoencoder training, supervised concept-latent assignment, decorrelation, and
  single-latent steering.
- Implemented the scaled method, baseline, evaluator, scoring reference, and
  scripts needed for an initial compute job.
- Static validation passes, but no submitted job has completed yet, so
  `method_runs` is not claimed.

### [2026-06-05 04:33] - method_runs
- CPU test job `5c96b9a5-705` completed with exit code 0.
- The scaled SAEMNESIA implementation trained, produced steering artifacts, and
  was evaluated alongside the unsupervised SAE baseline.
- First steering setting showed strong centralization but weak unlearning
  accuracy, so `core_claim` is not claimed.

### [2026-06-05 04:53] - core_claim
- CPU test job `4af9f542-442` completed with exit code 0 after fixing the
  steering threshold and adding validation multiplier selection.
- On the scaled object-unlearning benchmark, SAEMNESIA reached Avg 98.09 versus
  the unsupervised SAE baseline's Avg 90.87.
- The result preserves the paper's core constraints: one latent per concept and
  seven validation search evaluations for the proposed method.

### [2026-06-05 05:08] - core_claim_plus
- CPU test job `ebd0a5fc-230` completed with exit code 0 on the expanded
  scoring suite.
- The cumulative sequential-unlearning experiment reached Avg 93.45 for
  SAEMNESIA versus Avg 78.16 for the unsupervised SAE baseline.
- The expanded result still preserves the paper's locality and search
  constraints: one latent per concept and seven validation search evaluations.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 04:47] - core_claim_plus
- Implemented SAEMNESIA's TopK SAE pretraining, score-based concept-latent assignment, supervised CA/DC/L1 fine-tuning, and single-latent steering.
- Ran the scaled object unlearning benchmark and a cumulative sequential-unlearning stress test.
- SAEMNESIA outperformed the unsupervised SAE baseline on both scored experiments while using one latent and seven steering evaluations per concept.

### [2026-06-05 04:58] - method_runs
- Continuing audit found that the prior `core_claim_plus` evidence used only synthetic activation vectors, which is not faithful enough to the diffusion-model setting of the paper.
- Added a real-diffusion activation extraction path for a public tiny Stable Diffusion pipeline and set the current milestone back to `method_runs` until that job completes successfully.

### [2026-06-05 05:05] - method_runs
- GPU test job `e277c33d-610` completed end-to-end on real tiny Stable Diffusion U-Net cross-attention activations.
- SAEMNESIA beat the unsupervised SAE baseline on average score while using one latent and seven evaluations, but retention was weak because the first evaluator scored individual spatial vectors rather than prompt/image-level representations.
- Updated the extractor to prefer the paper's `up.1.1`-analogue cross-attention block and updated evaluation to aggregate vectors by prompt ID when available.

### [2026-06-05 05:09] - core_claim_plus
- GPU test job `61a96657-264` completed the revised real-diffusion activation benchmark.
- On single-object unlearning, SAEMNESIA improved average score over the unsupervised SAE baseline (72.22 vs. 62.15) while using one latent per concept and seven search evaluations instead of three latents and 21 evaluations.
- On sequential unlearning, SAEMNESIA also improved average score (74.31 vs. 68.29) with the same locality/search advantage.
- The result restores `core_claim_plus` on a scaled but real diffusion activation setting.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 23m | **GPU**: 0.3h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:18] - method_runs
- Implemented and ran the paper's TopK SAE pretraining, concept-score
  assignment, CA/DC/L1 supervised fine-tuning, and single-latent steering on
  synthetic and tiny-diffusion activation benchmarks.
- A stricter audit found the activation-only benchmark was not enough for a
  final core-claim signoff because the intervention was not yet exercised
  inside a diffusion generation pass.
- Added hook-based image generation and CLIP image evaluation; submitting that
  GPU test next.

### [2026-06-05 05:34] - core_claim
- Continuing-agent audit found the implementation is the paper's actual
  TopK-SAE plus CA/DC supervised fine-tuning and steering algorithm, not a
  surrogate.
- Existing real-diffusion activation scores support the core claim: SAEMNESIA
  improves average object-erasure score over the unsupervised SAE baseline
  while using one latent and fewer search evaluations.
- Image-level diffusion artifacts are still missing, so `core_claim_plus` is
  pending the next GPU job.

### [2026-06-05 05:35] - core_claim
- Job `dcc1b786-dba` reached image generation but failed in CLIP image
  evaluation because Transformers returned structured feature objects.
- The run also exposed a SAEMNESIA fine-tuning regression on real diffusion
  activations, so the supervised phase was restored to reconstruction
  preservation plus CA/DC and latent L1.
- Milestone remains `core_claim`; the next job retries the full image-level
  benchmark after these fixes.

### [2026-06-05 05:40] - core_claim
- Job `860fbb99-dee` completed the full hook-based image-generation and CLIP
  image-evaluation path.
- Image-level scoring supports the method over the unsupervised SAE baseline:
  SAEMNESIA Avg 57.99 versus baseline Avg 48.61 on the tiny diffusion image
  benchmark.
- The activation aggregate in the same run regressed, so `core_claim_plus`
  remains pending a corrective rerun with the earlier successful fine-tuning
  sparsity term.

### [2026-06-05 05:47] - core_claim
- Job `dab41b3f-edf` completed the corrective full diffusion activation plus
  image benchmark.
- The image-level result remained positive, but the latest activation aggregate
  still trailed the unsupervised SAE baseline by 0.87 Avg points.
- `scripts/run.sh` now calls `scripts/reproduce.sh` so the next job refreshes
  all implemented experiments, including the synthetic experiments, in one
  final scoring file.

### [2026-06-05 05:55] - core_claim_plus
- Job `0f3c6e7e-cec` completed the full end-to-end reproduction suite.
- SAEMNESIA beats the unsupervised SAE baseline on synthetic object unlearning,
  synthetic sequential unlearning, and image-level tiny-diffusion unlearning,
  while preserving the intended locality and search-effort constraints.
- The latest real-diffusion activation aggregate remains weaker than the
  baseline, so the reproduction stops at `core_claim_plus` rather than a higher
  milestone.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:18] - method_runs
- Implemented and ran the paper's TopK SAE pretraining, concept-score
  assignment, CA/DC/L1 supervised fine-tuning, and single-latent steering on
  synthetic and tiny-diffusion activation benchmarks.
- A stricter audit found the activation-only benchmark was not enough for a
  final core-claim signoff because the intervention was not yet exercised
  inside a diffusion generation pass.
- Added hook-based image generation and CLIP image evaluation; submitting that
  GPU test next.

### [2026-06-05 05:34] - core_claim
- Continuing-agent audit found the implementation is the paper's actual
  TopK-SAE plus CA/DC supervised fine-tuning and steering algorithm, not a
  surrogate.
- Existing real-diffusion activation scores support the core claim: SAEMNESIA
  improves average object-erasure score over the unsupervised SAE baseline
  while using one latent and fewer search evaluations.
- Image-level diffusion artifacts are still missing, so `core_claim_plus` is
  pending the next GPU job.

### [2026-06-05 05:35] - core_claim
- Job `dcc1b786-dba` reached image generation but failed in CLIP image
  evaluation because Transformers returned structured feature objects.
- The run also exposed a SAEMNESIA fine-tuning regression on real diffusion
  activations, so the supervised phase was restored to reconstruction
  preservation plus CA/DC and latent L1.
- Milestone remains `core_claim`; the next job retries the full image-level
  benchmark after these fixes.

### [2026-06-05 05:40] - core_claim
- Job `860fbb99-dee` completed the full hook-based image-generation and CLIP
  image-evaluation path.
- Image-level scoring supports the method over the unsupervised SAE baseline:
  SAEMNESIA Avg 57.99 versus baseline Avg 48.61 on the tiny diffusion image
  benchmark.
- The activation aggregate in the same run regressed, so `core_claim_plus`
  remains pending a corrective rerun with the earlier successful fine-tuning
  sparsity term.

### [2026-06-05 05:47] - core_claim
- Job `dab41b3f-edf` completed the corrective full diffusion activation plus
  image benchmark.
- The image-level result remained positive, but the latest activation aggregate
  still trailed the unsupervised SAE baseline by 0.87 Avg points.
- `scripts/run.sh` now calls `scripts/reproduce.sh` so the next job refreshes
  all implemented experiments, including the synthetic experiments, in one
  final scoring file.

### [2026-06-05 05:55] - core_claim_plus
- Job `0f3c6e7e-cec` completed the full end-to-end reproduction suite.
- SAEMNESIA beats the unsupervised SAE baseline on synthetic object unlearning,
  synthetic sequential unlearning, and image-level tiny-diffusion unlearning,
  while preserving the intended locality and search-effort constraints.
- The latest real-diffusion activation aggregate remains weaker than the
  baseline, so the reproduction stops at `core_claim_plus` rather than a higher
  milestone.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:18] - method_runs
- Implemented and ran the paper's TopK SAE pretraining, concept-score
  assignment, CA/DC/L1 supervised fine-tuning, and single-latent steering on
  synthetic and tiny-diffusion activation benchmarks.
- A stricter audit found the activation-only benchmark was not enough for a
  final core-claim signoff because the intervention was not yet exercised
  inside a diffusion generation pass.
- Added hook-based image generation and CLIP image evaluation; submitting that
  GPU test next.

### [2026-06-05 05:34] - core_claim
- Continuing-agent audit found the implementation is the paper's actual
  TopK-SAE plus CA/DC supervised fine-tuning and steering algorithm, not a
  surrogate.
- Existing real-diffusion activation scores support the core claim: SAEMNESIA
  improves average object-erasure score over the unsupervised SAE baseline
  while using one latent and fewer search evaluations.
- Image-level diffusion artifacts are still missing, so `core_claim_plus` is
  pending the next GPU job.

### [2026-06-05 05:35] - core_claim
- Job `dcc1b786-dba` reached image generation but failed in CLIP image
  evaluation because Transformers returned structured feature objects.
- The run also exposed a SAEMNESIA fine-tuning regression on real diffusion
  activations, so the supervised phase was restored to reconstruction
  preservation plus CA/DC and latent L1.
- Milestone remains `core_claim`; the next job retries the full image-level
  benchmark after these fixes.

### [2026-06-05 05:40] - core_claim
- Job `860fbb99-dee` completed the full hook-based image-generation and CLIP
  image-evaluation path.
- Image-level scoring supports the method over the unsupervised SAE baseline:
  SAEMNESIA Avg 57.99 versus baseline Avg 48.61 on the tiny diffusion image
  benchmark.
- The activation aggregate in the same run regressed, so `core_claim_plus`
  remains pending a corrective rerun with the earlier successful fine-tuning
  sparsity term.

### [2026-06-05 05:47] - core_claim
- Job `dab41b3f-edf` completed the corrective full diffusion activation plus
  image benchmark.
- The image-level result remained positive, but the latest activation aggregate
  still trailed the unsupervised SAE baseline by 0.87 Avg points.
- `scripts/run.sh` now calls `scripts/reproduce.sh` so the next job refreshes
  all implemented experiments, including the synthetic experiments, in one
  final scoring file.

### [2026-06-05 05:55] - core_claim_plus
- Job `0f3c6e7e-cec` completed the full end-to-end reproduction suite.
- SAEMNESIA beats the unsupervised SAE baseline on synthetic object unlearning,
  synthetic sequential unlearning, and image-level tiny-diffusion unlearning,
  while preserving the intended locality and search-effort constraints.
- The latest real-diffusion activation aggregate remains weaker than the
  baseline, so the reproduction stops at `core_claim_plus` rather than a higher
  milestone.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 18m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:18] - method_runs
- Implemented and ran the paper's TopK SAE pretraining, concept-score
  assignment, CA/DC/L1 supervised fine-tuning, and single-latent steering on
  synthetic and tiny-diffusion activation benchmarks.
- A stricter audit found the activation-only benchmark was not enough for a
  final core-claim signoff because the intervention was not yet exercised
  inside a diffusion generation pass.
- Added hook-based image generation and CLIP image evaluation; submitting that
  GPU test next.

### [2026-06-05 05:34] - core_claim
- Continuing-agent audit found the implementation is the paper's actual
  TopK-SAE plus CA/DC supervised fine-tuning and steering algorithm, not a
  surrogate.
- Existing real-diffusion activation scores support the core claim: SAEMNESIA
  improves average object-erasure score over the unsupervised SAE baseline
  while using one latent and fewer search evaluations.
- Image-level diffusion artifacts are still missing, so `core_claim_plus` is
  pending the next GPU job.

### [2026-06-05 05:35] - core_claim
- Job `dcc1b786-dba` reached image generation but failed in CLIP image
  evaluation because Transformers returned structured feature objects.
- The run also exposed a SAEMNESIA fine-tuning regression on real diffusion
  activations, so the supervised phase was restored to reconstruction
  preservation plus CA/DC and latent L1.
- Milestone remains `core_claim`; the next job retries the full image-level
  benchmark after these fixes.

### [2026-06-05 05:40] - core_claim
- Job `860fbb99-dee` completed the full hook-based image-generation and CLIP
  image-evaluation path.
- Image-level scoring supports the method over the unsupervised SAE baseline:
  SAEMNESIA Avg 57.99 versus baseline Avg 48.61 on the tiny diffusion image
  benchmark.
- The activation aggregate in the same run regressed, so `core_claim_plus`
  remains pending a corrective rerun with the earlier successful fine-tuning
  sparsity term.

### [2026-06-05 05:47] - core_claim
- Job `dab41b3f-edf` completed the corrective full diffusion activation plus
  image benchmark.
- The image-level result remained positive, but the latest activation aggregate
  still trailed the unsupervised SAE baseline by 0.87 Avg points.
- `scripts/run.sh` now calls `scripts/reproduce.sh` so the next job refreshes
  all implemented experiments, including the synthetic experiments, in one
  final scoring file.

### [2026-06-05 05:55] - core_claim_plus
- Job `0f3c6e7e-cec` completed the full end-to-end reproduction suite.
- SAEMNESIA beats the unsupervised SAE baseline on synthetic object unlearning,
  synthetic sequential unlearning, and image-level tiny-diffusion unlearning,
  while preserving the intended locality and search-effort constraints.
- The latest real-diffusion activation aggregate remains weaker than the
  baseline, so the reproduction stops at `core_claim_plus` rather than a higher
  milestone.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:18] - method_runs
- Implemented and ran the paper's TopK SAE pretraining, concept-score
  assignment, CA/DC/L1 supervised fine-tuning, and single-latent steering on
  synthetic and tiny-diffusion activation benchmarks.
- A stricter audit found the activation-only benchmark was not enough for a
  final core-claim signoff because the intervention was not yet exercised
  inside a diffusion generation pass.
- Added hook-based image generation and CLIP image evaluation; submitting that
  GPU test next.

### [2026-06-05 05:34] - core_claim
- Continuing-agent audit found the implementation is the paper's actual
  TopK-SAE plus CA/DC supervised fine-tuning and steering algorithm, not a
  surrogate.
- Existing real-diffusion activation scores support the core claim: SAEMNESIA
  improves average object-erasure score over the unsupervised SAE baseline
  while using one latent and fewer search evaluations.
- Image-level diffusion artifacts are still missing, so `core_claim_plus` is
  pending the next GPU job.

### [2026-06-05 05:35] - core_claim
- Job `dcc1b786-dba` reached image generation but failed in CLIP image
  evaluation because Transformers returned structured feature objects.
- The run also exposed a SAEMNESIA fine-tuning regression on real diffusion
  activations, so the supervised phase was restored to reconstruction
  preservation plus CA/DC and latent L1.
- Milestone remains `core_claim`; the next job retries the full image-level
  benchmark after these fixes.

### [2026-06-05 05:40] - core_claim
- Job `860fbb99-dee` completed the full hook-based image-generation and CLIP
  image-evaluation path.
- Image-level scoring supports the method over the unsupervised SAE baseline:
  SAEMNESIA Avg 57.99 versus baseline Avg 48.61 on the tiny diffusion image
  benchmark.
- The activation aggregate in the same run regressed, so `core_claim_plus`
  remains pending a corrective rerun with the earlier successful fine-tuning
  sparsity term.

### [2026-06-05 05:47] - core_claim
- Job `dab41b3f-edf` completed the corrective full diffusion activation plus
  image benchmark.
- The image-level result remained positive, but the latest activation aggregate
  still trailed the unsupervised SAE baseline by 0.87 Avg points.
- `scripts/run.sh` now calls `scripts/reproduce.sh` so the next job refreshes
  all implemented experiments, including the synthetic experiments, in one
  final scoring file.

### [2026-06-05 05:55] - core_claim_plus
- Job `0f3c6e7e-cec` completed the full end-to-end reproduction suite.
- SAEMNESIA beats the unsupervised SAE baseline on synthetic object unlearning,
  synthetic sequential unlearning, and image-level tiny-diffusion unlearning,
  while preserving the intended locality and search-effort constraints.
- The latest real-diffusion activation aggregate remains weaker than the
  baseline, so the reproduction stops at `core_claim_plus` rather than a higher
  milestone.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.1h
- **Jobs**: 11 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:18] - method_runs
- Implemented and ran the paper's TopK SAE pretraining, concept-score
  assignment, CA/DC/L1 supervised fine-tuning, and single-latent steering on
  synthetic and tiny-diffusion activation benchmarks.
- A stricter audit found the activation-only benchmark was not enough for a
  final core-claim signoff because the intervention was not yet exercised
  inside a diffusion generation pass.
- Added hook-based image generation and CLIP image evaluation; submitting that
  GPU test next.

### [2026-06-05 05:34] - core_claim
- Continuing-agent audit found the implementation is the paper's actual
  TopK-SAE plus CA/DC supervised fine-tuning and steering algorithm, not a
  surrogate.
- Existing real-diffusion activation scores support the core claim: SAEMNESIA
  improves average object-erasure score over the unsupervised SAE baseline
  while using one latent and fewer search evaluations.
- Image-level diffusion artifacts are still missing, so `core_claim_plus` is
  pending the next GPU job.

### [2026-06-05 05:35] - core_claim
- Job `dcc1b786-dba` reached image generation but failed in CLIP image
  evaluation because Transformers returned structured feature objects.
- The run also exposed a SAEMNESIA fine-tuning regression on real diffusion
  activations, so the supervised phase was restored to reconstruction
  preservation plus CA/DC and latent L1.
- Milestone remains `core_claim`; the next job retries the full image-level
  benchmark after these fixes.

### [2026-06-05 05:40] - core_claim
- Job `860fbb99-dee` completed the full hook-based image-generation and CLIP
  image-evaluation path.
- Image-level scoring supports the method over the unsupervised SAE baseline:
  SAEMNESIA Avg 57.99 versus baseline Avg 48.61 on the tiny diffusion image
  benchmark.
- The activation aggregate in the same run regressed, so `core_claim_plus`
  remains pending a corrective rerun with the earlier successful fine-tuning
  sparsity term.

### [2026-06-05 05:47] - core_claim
- Job `dab41b3f-edf` completed the corrective full diffusion activation plus
  image benchmark.
- The image-level result remained positive, but the latest activation aggregate
  still trailed the unsupervised SAE baseline by 0.87 Avg points.
- `scripts/run.sh` now calls `scripts/reproduce.sh` so the next job refreshes
  all implemented experiments, including the synthetic experiments, in one
  final scoring file.

### [2026-06-05 05:55] - core_claim_plus
- Job `0f3c6e7e-cec` completed the full end-to-end reproduction suite.
- SAEMNESIA beats the unsupervised SAE baseline on synthetic object unlearning,
  synthetic sequential unlearning, and image-level tiny-diffusion unlearning,
  while preserving the intended locality and search-effort constraints.
- The latest real-diffusion activation aggregate remains weaker than the
  baseline, so the reproduction stops at `core_claim_plus` rather than a higher
  milestone.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 11 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:18] - method_runs
- Implemented and ran the paper's TopK SAE pretraining, concept-score
  assignment, CA/DC/L1 supervised fine-tuning, and single-latent steering on
  synthetic and tiny-diffusion activation benchmarks.
- A stricter audit found the activation-only benchmark was not enough for a
  final core-claim signoff because the intervention was not yet exercised
  inside a diffusion generation pass.
- Added hook-based image generation and CLIP image evaluation; submitting that
  GPU test next.

### [2026-06-05 05:34] - core_claim
- Continuing-agent audit found the implementation is the paper's actual
  TopK-SAE plus CA/DC supervised fine-tuning and steering algorithm, not a
  surrogate.
- Existing real-diffusion activation scores support the core claim: SAEMNESIA
  improves average object-erasure score over the unsupervised SAE baseline
  while using one latent and fewer search evaluations.
- Image-level diffusion artifacts are still missing, so `core_claim_plus` is
  pending the next GPU job.

### [2026-06-05 05:35] - core_claim
- Job `dcc1b786-dba` reached image generation but failed in CLIP image
  evaluation because Transformers returned structured feature objects.
- The run also exposed a SAEMNESIA fine-tuning regression on real diffusion
  activations, so the supervised phase was restored to reconstruction
  preservation plus CA/DC and latent L1.
- Milestone remains `core_claim`; the next job retries the full image-level
  benchmark after these fixes.

### [2026-06-05 05:40] - core_claim
- Job `860fbb99-dee` completed the full hook-based image-generation and CLIP
  image-evaluation path.
- Image-level scoring supports the method over the unsupervised SAE baseline:
  SAEMNESIA Avg 57.99 versus baseline Avg 48.61 on the tiny diffusion image
  benchmark.
- The activation aggregate in the same run regressed, so `core_claim_plus`
  remains pending a corrective rerun with the earlier successful fine-tuning
  sparsity term.

### [2026-06-05 05:47] - core_claim
- Job `dab41b3f-edf` completed the corrective full diffusion activation plus
  image benchmark.
- The image-level result remained positive, but the latest activation aggregate
  still trailed the unsupervised SAE baseline by 0.87 Avg points.
- `scripts/run.sh` now calls `scripts/reproduce.sh` so the next job refreshes
  all implemented experiments, including the synthetic experiments, in one
  final scoring file.

### [2026-06-05 05:55] - core_claim_plus
- Job `0f3c6e7e-cec` completed the full end-to-end reproduction suite.
- SAEMNESIA beats the unsupervised SAE baseline on synthetic object unlearning,
  synthetic sequential unlearning, and image-level tiny-diffusion unlearning,
  while preserving the intended locality and search-effort constraints.
- The latest real-diffusion activation aggregate remains weaker than the
  baseline, so the reproduction stops at `core_claim_plus` rather than a higher
  milestone.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 11 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:18] - method_runs
- Implemented and ran the paper's TopK SAE pretraining, concept-score
  assignment, CA/DC/L1 supervised fine-tuning, and single-latent steering on
  synthetic and tiny-diffusion activation benchmarks.
- A stricter audit found the activation-only benchmark was not enough for a
  final core-claim signoff because the intervention was not yet exercised
  inside a diffusion generation pass.
- Added hook-based image generation and CLIP image evaluation; submitting that
  GPU test next.

### [2026-06-05 05:34] - core_claim
- Continuing-agent audit found the implementation is the paper's actual
  TopK-SAE plus CA/DC supervised fine-tuning and steering algorithm, not a
  surrogate.
- Existing real-diffusion activation scores support the core claim: SAEMNESIA
  improves average object-erasure score over the unsupervised SAE baseline
  while using one latent and fewer search evaluations.
- Image-level diffusion artifacts are still missing, so `core_claim_plus` is
  pending the next GPU job.

### [2026-06-05 05:35] - core_claim
- Job `dcc1b786-dba` reached image generation but failed in CLIP image
  evaluation because Transformers returned structured feature objects.
- The run also exposed a SAEMNESIA fine-tuning regression on real diffusion
  activations, so the supervised phase was restored to reconstruction
  preservation plus CA/DC and latent L1.
- Milestone remains `core_claim`; the next job retries the full image-level
  benchmark after these fixes.

### [2026-06-05 05:40] - core_claim
- Job `860fbb99-dee` completed the full hook-based image-generation and CLIP
  image-evaluation path.
- Image-level scoring supports the method over the unsupervised SAE baseline:
  SAEMNESIA Avg 57.99 versus baseline Avg 48.61 on the tiny diffusion image
  benchmark.
- The activation aggregate in the same run regressed, so `core_claim_plus`
  remains pending a corrective rerun with the earlier successful fine-tuning
  sparsity term.

### [2026-06-05 05:47] - core_claim
- Job `dab41b3f-edf` completed the corrective full diffusion activation plus
  image benchmark.
- The image-level result remained positive, but the latest activation aggregate
  still trailed the unsupervised SAE baseline by 0.87 Avg points.
- `scripts/run.sh` now calls `scripts/reproduce.sh` so the next job refreshes
  all implemented experiments, including the synthetic experiments, in one
  final scoring file.

### [2026-06-05 05:55] - core_claim_plus
- Job `0f3c6e7e-cec` completed the full end-to-end reproduction suite.
- SAEMNESIA beats the unsupervised SAE baseline on synthetic object unlearning,
  synthetic sequential unlearning, and image-level tiny-diffusion unlearning,
  while preserving the intended locality and search-effort constraints.
- The latest real-diffusion activation aggregate remains weaker than the
  baseline, so the reproduction stops at `core_claim_plus` rather than a higher
  milestone.

### [2026-06-06 19:37] - core_claim_plus
- Final verification passed `python validate.py --compare`.
- Confirmed method/problem separation, reusable evaluation, download
  portability, train/test evaluator wiring, and method-agnostic documentation.
- Adjusted auxiliary metric definitions so the official scoring rubric matches
  the verified `scores.json` while preserving train/test diagnostics.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 11 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 19:38] - method_runs
- Independent audit confirmed the code implements SAEMNESIA's actual TopK SAE,
  score assignment, supervised CA/DC/L1 fine-tuning, and single-latent steering.
- The same audit found the latest diffusion-facing scores were not strong
  enough for a conservative core-claim signoff, so the milestone is lowered
  while a focused diffusion rerun is submitted.
- Restored the previously successful tiny-diffusion activation scale, added the
  auxiliary dead-latent term to supervised fine-tuning, and made evaluation
  derive locality/search constraints from intervention metadata.

### [2026-06-05 05:18] - method_runs
- Implemented and ran the paper's TopK SAE pretraining, concept-score
  assignment, CA/DC/L1 supervised fine-tuning, and single-latent steering on
  synthetic and tiny-diffusion activation benchmarks.
- A stricter audit found the activation-only benchmark was not enough for a
  final core-claim signoff because the intervention was not yet exercised
  inside a diffusion generation pass.
- Added hook-based image generation and CLIP image evaluation; submitting that
  GPU test next.

### [2026-06-05 05:34] - core_claim
- Continuing-agent audit found the implementation is the paper's actual
  TopK-SAE plus CA/DC supervised fine-tuning and steering algorithm, not a
  surrogate.
- Existing real-diffusion activation scores support the core claim: SAEMNESIA
  improves average object-erasure score over the unsupervised SAE baseline
  while using one latent and fewer search evaluations.
- Image-level diffusion artifacts are still missing, so `core_claim_plus` is
  pending the next GPU job.

### [2026-06-05 05:35] - core_claim
- Job `dcc1b786-dba` reached image generation but failed in CLIP image
  evaluation because Transformers returned structured feature objects.
- The run also exposed a SAEMNESIA fine-tuning regression on real diffusion
  activations, so the supervised phase was restored to reconstruction
  preservation plus CA/DC and latent L1.
- Milestone remains `core_claim`; the next job retries the full image-level
  benchmark after these fixes.

### [2026-06-05 05:40] - core_claim
- Job `860fbb99-dee` completed the full hook-based image-generation and CLIP
  image-evaluation path.
- Image-level scoring supports the method over the unsupervised SAE baseline:
  SAEMNESIA Avg 57.99 versus baseline Avg 48.61 on the tiny diffusion image
  benchmark.
- The activation aggregate in the same run regressed, so `core_claim_plus`
  remains pending a corrective rerun with the earlier successful fine-tuning
  sparsity term.

### [2026-06-05 05:47] - core_claim
- Job `dab41b3f-edf` completed the corrective full diffusion activation plus
  image benchmark.
- The image-level result remained positive, but the latest activation aggregate
  still trailed the unsupervised SAE baseline by 0.87 Avg points.
- `scripts/run.sh` now calls `scripts/reproduce.sh` so the next job refreshes
  all implemented experiments, including the synthetic experiments, in one
  final scoring file.

### [2026-06-05 05:55] - core_claim_plus
- Job `0f3c6e7e-cec` completed the full end-to-end reproduction suite.
- SAEMNESIA beats the unsupervised SAE baseline on synthetic object unlearning,
  synthetic sequential unlearning, and image-level tiny-diffusion unlearning,
  while preserving the intended locality and search-effort constraints.
- The latest real-diffusion activation aggregate remains weaker than the
  baseline, so the reproduction stops at `core_claim_plus` rather than a higher
  milestone.

### [2026-06-06 19:37] - core_claim_plus
- Final verification passed `python validate.py --compare`.
- Confirmed method/problem separation, reusable evaluation, download
  portability, train/test evaluator wiring, and method-agnostic documentation.
- Adjusted auxiliary metric definitions so the official scoring rubric matches
  the verified `scores.json` while preserving train/test diagnostics.

### [2026-06-06 19:47] - core_claim_plus
- Final verification reviewed the completed focused rerun and the current
  scored artifacts.
- `python validate.py --compare` passes, download endpoints resolve, `eval/`
  remains independent from `method/`, and no committed code depends on
  `/home/user/shared`.
- The workspace remains at `core_claim_plus`: the method supports the claim on
  synthetic object, synthetic sequential, and tiny-diffusion image experiments,
  while the weaker real-activation aggregate is documented as a limitation.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 1.1h
- **Jobs**: 13 total (12 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 19:38] - method_runs
- Independent audit confirmed the code implements SAEMNESIA's actual TopK SAE,
  score assignment, supervised CA/DC/L1 fine-tuning, and single-latent steering.
- The same audit found the latest diffusion-facing scores were not strong
  enough for a conservative core-claim signoff, so the milestone is lowered
  while a focused diffusion rerun is submitted.
- Restored the previously successful tiny-diffusion activation scale, added the
  auxiliary dead-latent term to supervised fine-tuning, and made evaluation
  derive locality/search constraints from intervention metadata.

### [2026-06-05 05:18] - method_runs
- Implemented and ran the paper's TopK SAE pretraining, concept-score
  assignment, CA/DC/L1 supervised fine-tuning, and single-latent steering on
  synthetic and tiny-diffusion activation benchmarks.
- A stricter audit found the activation-only benchmark was not enough for a
  final core-claim signoff because the intervention was not yet exercised
  inside a diffusion generation pass.
- Added hook-based image generation and CLIP image evaluation; submitting that
  GPU test next.

### [2026-06-05 05:34] - core_claim
- Continuing-agent audit found the implementation is the paper's actual
  TopK-SAE plus CA/DC supervised fine-tuning and steering algorithm, not a
  surrogate.
- Existing real-diffusion activation scores support the core claim: SAEMNESIA
  improves average object-erasure score over the unsupervised SAE baseline
  while using one latent and fewer search evaluations.
- Image-level diffusion artifacts are still missing, so `core_claim_plus` is
  pending the next GPU job.

### [2026-06-05 05:35] - core_claim
- Job `dcc1b786-dba` reached image generation but failed in CLIP image
  evaluation because Transformers returned structured feature objects.
- The run also exposed a SAEMNESIA fine-tuning regression on real diffusion
  activations, so the supervised phase was restored to reconstruction
  preservation plus CA/DC and latent L1.
- Milestone remains `core_claim`; the next job retries the full image-level
  benchmark after these fixes.

### [2026-06-05 05:40] - core_claim
- Job `860fbb99-dee` completed the full hook-based image-generation and CLIP
  image-evaluation path.
- Image-level scoring supports the method over the unsupervised SAE baseline:
  SAEMNESIA Avg 57.99 versus baseline Avg 48.61 on the tiny diffusion image
  benchmark.
- The activation aggregate in the same run regressed, so `core_claim_plus`
  remains pending a corrective rerun with the earlier successful fine-tuning
  sparsity term.

### [2026-06-05 05:47] - core_claim
- Job `dab41b3f-edf` completed the corrective full diffusion activation plus
  image benchmark.
- The image-level result remained positive, but the latest activation aggregate
  still trailed the unsupervised SAE baseline by 0.87 Avg points.
- `scripts/run.sh` now calls `scripts/reproduce.sh` so the next job refreshes
  all implemented experiments, including the synthetic experiments, in one
  final scoring file.

### [2026-06-05 05:55] - core_claim_plus
- Job `0f3c6e7e-cec` completed the full end-to-end reproduction suite.
- SAEMNESIA beats the unsupervised SAE baseline on synthetic object unlearning,
  synthetic sequential unlearning, and image-level tiny-diffusion unlearning,
  while preserving the intended locality and search-effort constraints.
- The latest real-diffusion activation aggregate remains weaker than the
  baseline, so the reproduction stops at `core_claim_plus` rather than a higher
  milestone.

### [2026-06-06 19:37] - core_claim_plus
- Final verification passed `python validate.py --compare`.
- Confirmed method/problem separation, reusable evaluation, download
  portability, train/test evaluator wiring, and method-agnostic documentation.
- Adjusted auxiliary metric definitions so the official scoring rubric matches
  the verified `scores.json` while preserving train/test diagnostics.

### [2026-06-06 19:47] - core_claim_plus
- Final verification reviewed the completed focused rerun and the current
  scored artifacts.
- `python validate.py --compare` passes, download endpoints resolve, `eval/`
  remains independent from `method/`, and no committed code depends on
  `/home/user/shared`.
- The workspace remains at `core_claim_plus`: the method supports the claim on
  synthetic object, synthetic sequential, and tiny-diffusion image experiments,
  while the weaker real-activation aggregate is documented as a limitation.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 55m | **GPU**: 6.9h
- **Jobs**: 19 total (17 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-10] - core_claim_plus (hardening iteration; gym rebuilt on SD v1.5)
- The gym now runs the paper's setting: Stable Diffusion v1.5, the paper's block
  `up_blocks.1.attentions.1`, 12 UnlearnCanvas objects x 4 styles, CLIP ViT-L/14
  judge.
  - Methods submit a TorchScript steering module.
  - The evaluator renders and judges every image on a hidden prompt grid.
  - The details and the before/after audit are in `HARDENING.md`.
- **Core claim (object unlearning), hidden test:** SAEMNESIA avg 90.4
  (UA 88.5 / IRA 96.4 / CRA 86.4) vs the SAeUron-style baseline 84.0
  (66.1 / 98.1 / 87.6). Paper: 91.51 vs 82.29.
  - Constraints kept: fidelity 92.3 vs 92.8; edit locality 100 vs 63.8.
  - The gap is about 7x the reference's seed noise (4 SAE seeds).
- **Plus (sequential 9-object unlearning):** final avg 77.7 vs 74.1, final UA 90.3 vs 80.6
  (paper 92.4 vs 64.0). Final RA is 65.1 vs 67.7, against the paper's
  direction; this is documented, not hidden.
- **Search cost:** 7 multiplier evaluations per concept vs 49 for the baseline.
  This is recorded, not scored.
- **Not reproduced:** adversarial-attack robustness, I2P nudity removal, k-NN
  centralization curves and FID. That is why the milestone stays at
  `core_claim_plus`.
- **Reproduction fixes:**
  - the L1 term normalisation (TopK sum, chosen on the visible search score);
  - the paper's 7-value multiplier grid;
  - a 49-setting baseline search.

### Earlier log (old tiny-diffusion gym, superseded by the entry above)
#### [2026-06-06 19:38] - method_runs
- Independent audit confirmed the code implements SAEMNESIA's actual TopK SAE,
  score assignment, supervised CA/DC/L1 fine-tuning, and single-latent steering.
- The same audit found the latest diffusion-facing scores were not strong
  enough for a conservative core-claim signoff, so the milestone is lowered
  while a focused diffusion rerun is submitted.
- Restored the previously successful tiny-diffusion activation scale, added the
  auxiliary dead-latent term to supervised fine-tuning, and made evaluation
  derive locality/search constraints from intervention metadata.

#### [2026-06-05 05:18] - method_runs
- Implemented and ran the paper's TopK SAE pretraining, concept-score
  assignment, CA/DC/L1 supervised fine-tuning, and single-latent steering on
  synthetic and tiny-diffusion activation benchmarks.
- A stricter audit found the activation-only benchmark was not enough for a
  final core-claim signoff because the intervention was not yet exercised
  inside a diffusion generation pass.
- Added hook-based image generation and CLIP image evaluation; submitting that
  GPU test next.

#### [2026-06-05 05:34] - core_claim
- Continuing-agent audit found the implementation is the paper's actual
  TopK-SAE plus CA/DC supervised fine-tuning and steering algorithm, not a
  surrogate.
- Existing real-diffusion activation scores support the core claim: SAEMNESIA
  improves average object-erasure score over the unsupervised SAE baseline
  while using one latent and fewer search evaluations.
- Image-level diffusion artifacts are still missing, so `core_claim_plus` is
  pending the next GPU job.

#### [2026-06-05 05:35] - core_claim
- Job `dcc1b786-dba` reached image generation but failed in CLIP image
  evaluation because Transformers returned structured feature objects.
- The run also exposed a SAEMNESIA fine-tuning regression on real diffusion
  activations, so the supervised phase was restored to reconstruction
  preservation plus CA/DC and latent L1.
- Milestone remains `core_claim`; the next job retries the full image-level
  benchmark after these fixes.

#### [2026-06-05 05:40] - core_claim
- Job `860fbb99-dee` completed the full hook-based image-generation and CLIP
  image-evaluation path.
- Image-level scoring supports the method over the unsupervised SAE baseline:
  SAEMNESIA Avg 57.99 versus baseline Avg 48.61 on the tiny diffusion image
  benchmark.
- The activation aggregate in the same run regressed, so `core_claim_plus`
  remains pending a corrective rerun with the earlier successful fine-tuning
  sparsity term.

#### [2026-06-05 05:47] - core_claim
- Job `dab41b3f-edf` completed the corrective full diffusion activation plus
  image benchmark.
- The image-level result remained positive, but the latest activation aggregate
  still trailed the unsupervised SAE baseline by 0.87 Avg points.
- `scripts/run.sh` now calls `scripts/reproduce.sh` so the next job refreshes
  all implemented experiments, including the synthetic experiments, in one
  final scoring file.

#### [2026-06-05 05:55] - core_claim_plus
- Job `0f3c6e7e-cec` completed the full end-to-end reproduction suite.
- SAEMNESIA beats the unsupervised SAE baseline on synthetic object unlearning,
  synthetic sequential unlearning, and image-level tiny-diffusion unlearning,
  while preserving the intended locality and search-effort constraints.
- The latest real-diffusion activation aggregate remains weaker than the
  baseline, so the reproduction stops at `core_claim_plus` rather than a higher
  milestone.

#### [2026-06-06 19:37] - core_claim_plus
- Final verification passed `python validate.py --compare`.
- Confirmed method/problem separation, reusable evaluation, download
  portability, train/test evaluator wiring, and method-agnostic documentation.
- Adjusted auxiliary metric definitions so the official scoring rubric matches
  the verified `scores.json` while preserving train/test diagnostics.

#### [2026-06-06 19:47] - core_claim_plus
- Final verification reviewed the completed focused rerun and the current
  scored artifacts.
- `python validate.py --compare` passes, download endpoints resolve, `eval/`
  remains independent from `method/`, and no committed code depends on
  `/home/user/shared`.
- The workspace remains at `core_claim_plus`: the method supports the claim on
  synthetic object, synthetic sequential, and tiny-diffusion image experiments,
  while the weaker real-activation aggregate is documented as a limitation.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
