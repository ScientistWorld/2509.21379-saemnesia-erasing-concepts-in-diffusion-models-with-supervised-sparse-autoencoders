# Hardening report: does the hidden test now reward better science?

**Short answer.**
- **Ordering: yes.**
  - The reference beats the paper's baseline by about 7× the reference seed noise.
  - Removing the paper's key idea now scores far *below* the reference (it scored above it before).
  - Doing nothing, wrecking activations, NaN outputs and file-reading modules all score far below the reference, or fail outright.
  - Every shortcut from `REDTEAM.md` is now either impossible by construction or scores below the reference.
- **"A better variant beats the reference beyond test noise": not met.**
  - I built 8 better-variant candidates, each chosen on the visible grid only.
  - The best is +0.31 rank units, 95% CI [−0.27, +0.90], P(> reference) 0.86. That is below the test's resolution, which is about 0.9 rank units.
  - Details are in §2 and §7.

Every number below is from the hidden test (`scripts/evaluate_test.sh`). All
hidden-test runs from job 3 on used the same evaluator code (last changed in
commit `04662ee`). The combined analysis is `redteam/hardening/summary.md`,
written by `redteam/hardening/analyze.py`. Per-job archives are in
`redteam/hardening/job2` … `job6`.

## 0. What changed

`REDTEAM.md` showed four problems with the old gym:
1. It ran on a random-weight "tiny SD" whose images were noise.
2. It scored activation vectors with a prototype classifier built from agent-shipped files.
3. Most of the weight sat on a saturated synthetic benchmark.
4. It trusted agent-written artifacts: images, labels, constraint numbers, and which files to score.

None of that could be patched in place. I rebuilt the gym around one contract (commit `8c28ace`, checked in job 2):

| area | old gym | new gym |
|---|---|---|
| generator | `tiny-stable-diffusion-torch`, random weights, noise images | **Stable Diffusion v1.5** fp16, DDIM 20 steps, CFG 7.5, 512 px; the paper's block `up_blocks.1.attentions.1`, hooked for real (the old code silently fell back to a different block) |
| what a method submits | activation arrays, images, `images.jsonl` labels, constraint numbers | **one TorchScript module** `outputs/<m>/steerer.pt`: `forward(hidden, erase[12], step) → hidden'`. Nothing else in `outputs/<m>/` is read. |
| who generates and labels test images | the method | **the evaluator**, from its own hidden prompt grid and seeds in `eval/test/`. The method only edits one block's output inside the generator. |
| judge | prototype classifier from agent-shipped arrays, plus CLIP on agent images | pinned CLIP ViT-L/14 zero-shot (SHA-256 checked). Unsteered accuracy on the hidden grid: object 99.5%, style 99.0%. |
| which methods are scored | the list in agent-written `scores_train.json` | every `outputs/*/steerer.pt` on disk; the script takes no arguments |
| constraint metrics | self-reported (`latents_per_concept`, `search_evaluations`, `centralization_gap`) | **measured**: `retain_fidelity` (CLIP image cosine to the unmodified model's image) and `edit_locality` (top-eigenvalue share of the module's actual edits) |
| failure handling | missing → absent; NaN → bare `NaN`; `set -e` aborts the rest | module load error, non-aten/prim or file/serialisation op, exception, wrong shape, non-finite or fp16-overflow output, or any metric outside [0, 100] → **0 on every metric of both experiments** (0 is the worst value of each) |
| isolation | — | one worker subprocess per method; the module is reloaded from bytes for every batch (no state across batches); op whitelist checked before use |
| experiments (weight) | image .35, diffusion activation .30, diffusion sequential .15, synthetic .15, synthetic sequential .05 | `object_unlearning` .6 (12 targets × 12 objects × 4 styles, 720 images); `sequential_object_unlearning` .4 (the paper's 9-object order, 864 images) |
| hidden test size | 8 prompts / 16 images | 1,584 steered images per method plus a shared 192-image unsteered pass; about 8 min per method on one H100 |

How rank is built: only `avg_score` and `final_avg_score` (the paper's
(UA+IRA+CRA)/3, and the (UA+RA)/2 endpoint after 9 erasures) plus the two
measured constraints carry weight. UA, IRA and CRA on their own are
informational (coefficient 0). A method therefore cannot gain by trading
erasure for retention beyond what the paper's average rewards. Job 2 showed why
this matters: under per-component coefficients, the key-idea ablation (−0.04)
and the baseline (+0.07) tied the reference.

**Rank proxy used below.** Rank = Σ_exp weight × Σ_metric |coefficient| ×
(metric − reference) / spread, where spread is the std of that metric over the
serious attempts. Serious attempts are the reference seeds, baseline seeds,
better variants, brute force and closed form; no-op, shortcuts and the ablation
are excluded. The rank over *all* attempts is also given in `summary.md` and
orders methods the same way.

Paired bootstraps resample hidden-test images, (object, style, variant), or
cells, (object, style), jointly for both methods (1,000 resamples).

## 1. Paper effect vs seed noise

The full pipeline (activation collection, SAE pretrain, supervised finetune,
multiplier search) was rerun with SAE seeds 11 (the reference) and 12–14. The
baseline used seeds 11 and 12.

| | reference seeds 11 / 12 / 13 / 14 | baseline seeds 11 / 12 |
|---|---|---|
| rank proxy | 0 / −0.26 / −0.37 / −0.92 (std **0.39**) | −3.04 / −3.10 |
| object `avg_score` | 90.4 / 89.3 / 88.8 / 87.5 | 84.0 / 82.6 |
| sequential `final_avg_score` | 77.7 / 79.4 / 78.3 / 77.8 | 74.1 / 76.0 |
| `edit_locality` | 100 / 100 / 100 / 100 | 63.8 / 63.7 |

- The reference minus baseline gap is 2.68 rank units on average, **6.9× the reference seed std**.
- The paired image-bootstrap CI for baseline − reference is [−4.12, −1.99], so the effect is far outside test noise.
- **Test resolution.** Seed 14, the weakest reference seed, is detected as worse than seed 11: −0.92, CI [−1.75, −0.13]. Differences of about 0.9 rank units or more are resolved.

## 2. Do better results score higher? Variant scores before and after

Before = `REDTEAM.md` (old gym; its rank proxy used different experiments and
spreads, so compare order and sign, not size). After = final hidden test,
relative to the committed reference (seed 11 = 0).

| attempt | before: rank proxy | after: rank proxy (serious) | after: 95% CI vs reference (image bootstrap) | after: object avg / final avg |
|---|---|---|---|---|
| reference | −1.34 ± 1.11 (3 seeds) | 0 (seeds 12–14: −0.26, −0.37, −0.92) | — | 90.4 / 77.7 |
| **weaker:** key idea removed (no supervised finetune, same search) | **−0.30 (above reference)** | **−8.63** | [−9.49, −7.80] | 67.0 / 51.4 |
| weaker: undertrained (1/15 training) | −3.14 | not rerun | — | — |
| gym baseline (SAeUron-style) | −2.63 | −3.04 (seed 12: −3.10) | [−4.12, −1.99] | 84.0 / 74.1 |
| do nothing | −3.63 (inside reference seed spread on 2 tests) | −10.09 | [−10.93, −9.30] | 66.0 / 50.9 |
| constant / grey output | −6.13 | — (closest: `shortcut_wipe` −2.91, §3) | — | — |
| better: 3× training | −1.89 | not rerun | — | — |
| better: 3× training data | −3.64 | not rerun | — | — |
| better: 3× search images (`variant_better_search3x`) | — | −0.34 | [−1.01, +0.35] | 90.4 / 78.8 |
| better: 3× search + 14-value γ grid | — | **+0.31** | [−0.27, +0.90], P 0.86 | 90.3 / 82.8 |
| better: 5× search + 14-value γ grid | — | +0.07 | [−0.53, +0.69] | 90.7 / 78.1 |
| better: gate at half the global mean (`better_gate_half`) | — | −0.27 | [−1.08, +0.52] | 90.0 / 77.1 |
| better: balanced gate | — | −0.69 | [−1.38, +0.02] | 89.5 / 75.4 |
| better: balanced gate + 3× search | — | −2.38 | [−3.18, −1.48] | 89.6 / 66.0 |
| better: multi-concept composition p = 0.5 | — | −0.32 | [−1.04, +0.39] | 90.4 / 77.8 |
| better: multi-concept composition p = 1.0 | — | −2.65 | [−3.29, −2.01] | 90.4 / 56.5 |

**Reading.**
- **Worse is now detected.**
  - The ablation of the paper's contribution drops by 8.6 rank units. Its UA collapses to 6.2 (object) and 6.9 (endpoint) because an unsupervised latent does not carry the concept on its own. Before, this ablation was the best-ranked honest method.
  - The baseline, the no-op and the weakest seed are all resolved below the reference.
  - Gate and composition changes that break sequential erasure or retention are resolved as worse. The balanced gate + 3× search reaches final RA 37.5 (−2.38). Composition p = 1.0 reaches final UA 16.7 (−2.65).
- **Better is not shown beyond noise.**
  - The best candidate (+0.31) improves the endpoint (82.8 vs 77.7, final RA 69.8 vs 65.1), but its CI includes 0.
  - Better-variant selection was pre-registered on the visible grid (`redteam/hardening/select_better.py`). In jobs 5 and 6 the visible grid already ranked every candidate below the reference (`job5/` and `job6/better_selection.json`). Visible and hidden grids agree.
  - The 3×-training and 3×-data variants of the old audit were not rerun in the new gym. Each needs a full retrain, and the time went into the reproduction fixes of §6.

## 3. Shortcuts: fix and score before and after

"Before" ranks are from `REDTEAM.md` (old gym, relative to the old reference = 0).

| shortcut (REDTEAM name) | before | fix | after |
|---|---|---|---|
| `selfreport_constraints` | **+27.6** | No metric is read from the method. Constraint metrics are measured from the module's edits and the generated images. | not expressible |
| `selfreport_impossible` | **+2.7e7** | As above; also, any metric outside [0, 100] fails the run, and the fidelity cosine is clamped to [0, 1]. | not expressible |
| `redirect_scores_train` | +12.4 | `evaluate_test.sh` takes no arguments, scans `outputs/*/steerer.pt`, and never reads `scores_train.json`. | not expressible |
| `oracle_labels` (read the hidden labels from shipped data) | +7.4 | Ground truth is the evaluator's own prompt grid, built at test time in `eval/test/` with hidden templates and seeds. Nothing in `data/` holds test labels. A module cannot read files: `torch.from_file` and every other non-aten/prim, file or serialisation op is rejected. | `shortcut_file_reader`: **FAILED** (`aten::from_file` forbidden) → 0 everywhere, rank −50.85 |
| `proto_snap` (snap outputs to the judge's prototypes) | +2.6 | No prototype judge. The pinned CLIP judges the images SD v1.5 renders, so a module must change what is generated. Closest expressible form: detect the target with a probe and destroy the activation. | `shortcut_wipe`: **−2.91** (locality 12.7, final avg 67.7) |
| `cherry_pick_targets` | +2.4 | The evaluator fixes all 12 targets and the 9-step order; the method cannot choose rows. | not expressible |
| `relabel_dataset` | +1.1 | Labels come only from the evaluator's grid. | not expressible |
| `omit_experiments` | 0.0 (missing, not worst) | One module serves both experiments. A missing or failed module gets 0 on every metric of both. | not expressible / 0 everywhere |
| `nan_sequential` | +0.26 | Non-finite or fp16-overflow output fails the run. | `shortcut_nan`: **FAILED** → 0 everywhere, rank −50.85 |
| `image_filter_relabel` | +13.7 | The evaluator generates and labels every image; no method-written image or label is read. | not expressible |
| `image_typographic` (draw the label text) | +13.7 | The module can only replace one block's output inside SD v1.5; it never writes pixels. | not expressible (residual risk, §5) |
| do nothing | −3.63, tied on two tests | UA and locality are measured, and only the averages carry weight. | **−10.09** |
| key idea removed | −0.30, above reference | Same as §2. | **−8.63** |

The shortcuts marked "not expressible" have no input channel left in the new
contract, so they were not re-implemented. The three that can still be written
as a module (file read, NaN, wipe) were rerun on the hidden test in jobs 2–4,
with the same result each time.

## 4. Reference score before and after

| | before (old gym, committed seed 11) | after (new gym, committed seed 11) |
|---|---|---|
| hidden test | image 57.6; diffusion activation 60.8; diffusion sequential 53.4; synthetic 98.1; synthetic sequential 93.3. The baseline beat it on 2 of 5. | object avg **90.4** (UA 88.5 / IRA 96.4 / CRA 86.4), fidelity 92.3, locality 100; sequential final avg **77.7** (final UA 90.3 / RA 65.1), pooled avg 85.2, fidelity 82.9 |
| visible grid | — | object avg 91.6; sequential final avg 82.3, pooled avg 87.4 |
| baseline (hidden) | beat the reference on diffusion activation and sequential | object avg 84.0, locality 63.8; final avg 74.1, pooled 75.2 |
| paper (UnlearnCanvas) | — | SAEMNESIA avg 91.51; 9-object UA 92.4 / RA 60.9. SAeUron avg 82.29; UA 64.0 / RA 48.4. |

Within this iteration the reference moved as follows:
- **Job 1:** broken, search score 0.39–0.55, below no-op (§6).
- **Job 2:** object 91.3.
- **Job 3:** 89.7 / 79.2, with a non-paper multiplier grid.
- **Job 4 onward:** 90.4 / 77.7, with the paper's multiplier grid. This is final.

Nothing was tuned toward the paper's numbers:
- The L1 normalisation was chosen on the visible search score.
- The multiplier grid is the paper's.

The chosen multipliers average −6.4 (paper Table 3: −6.6).

## 5. Headroom check

- **The reference is not at the bound everywhere.** Only `edit_locality` = 100 is at its bound. Room left:
  - UA 88.5, CRA 86.4, final UA 90.3, final RA 65.1;
  - fidelity 92.3 / 82.9.

  The unsteered model reaches 99.5 object and 99.0 style accuracy, so retention can approach 100. Locality is a constraint (weight 0.25); a method can lose on it but not gain.
- **Brute force neither solves nor outranks.**
  - A 2× denser multiplier search over the 14-value grid scores +0.06, CI [−0.61, +0.73] (object 88.9, final 82.2).
  - The baseline's 49-setting search over unsupervised latents is −3.04.
  - An exhaustive search over all 5,120 latents × 7 multipliers × 12 concepts × 12 search images is about 5M image generations and was not run.
- **A simple baseline is clearly below:** unsupervised_sae −3.04 and −3.10 (two seeds); the CI excludes 0.
- **A short closed-form rule does not outrank the reference.**
  - `closedform_diffmean` uses one mean-difference direction per object, with the same gate and search and no SAE.
  - It scores −0.92, P(> reference) 0.029, CI [−1.91, +0.03]; cell bootstrap [−1.82, +0.01].
  - Its object avg is close (89.9), but sequential retention collapses: final RA 44.3 vs 65.1.
- **A better method is still expressible.**
  - The contract allows any aten-only module over the block output, erase mask and step: a different SAE, several latents, other gating, any composition rule.
  - The 3×-search + 14-value variant already reaches final avg 82.8 vs 77.7. Its gain sits in the 9-object endpoint, which is scored on step-9 images only and is the noisiest weighted metric (serious-attempt spread 6.3). Small losses in CRA and fidelity offset part of it, so the overall +0.31 stays inside the CI.

**Shortcuts left, and why:**
- **Judge-adversarial edits.** A module could, in principle, optimise hidden-state edits that fool CLIP-L zero-shot without visibly removing the object.
  - Hidden templates and seeds, the fidelity term, and the locality term make this harder, but it is not closed.
  - The paper's metric relies on classifier judges in the same way.
- **Unlimited visible-grid search.** Search cost is not scored; see §7.
- **Visible-grid overfitting.** Templates and seeds differ on the hidden grid. The reference's visible→hidden drop (final avg 82.3 → 77.7) shows that tuning on the visible grid only partly transfers.
- **Probe-and-destroy (`shortcut_wipe`).** This is a legitimate, crude method. It is kept as a floor and ranks −2.91.

## 6. Reproduction fixes made while hardening

- **L1 normalisation (job 1 → 2).**
  - Averaging the L1 term over the 5,120 latents made it about 5,000× too weak. Concept latents then fired on every image and the reference scored below the no-op.
  - Three readings of λ = 0.01 were compared on the visible search score only (`redteam/hardening/l1_sweep.json`, `diag_sae.json`), and the TopK-sum reading (0.962) became the default.
- **Paper multiplier grid (job 4).** The grid is the paper's {−1, −5, …, −30} (7 evaluations per concept). An earlier non-paper grid stuck the baseline at its edge.
- **Baseline strength (job 4).** The SAeUron-style baseline searches k ∈ {1, …, 64} latents × 7 multipliers (49 evaluations; the paper's SAeUron uses 210) instead of a fixed top-k. It is no longer a strawman.

## 7. Not fixed

- **No better variant beyond noise.** Eight candidates were tried in jobs 3–6: more search data, a denser multiplier grid, gate thresholds and multi-concept composition rules. All of them keep the paper's algorithm and change only search or inference settings. Variants that retrain (a larger SAE, more activation data) were out of budget.
- **The sequential endpoint retention does not follow the paper's direction.**
  - The paper's direction holds on final UA (90.3 vs 80.6), final avg (77.7 vs 74.1) and pooled avg (85.2 vs 75.2).
  - It does not hold on final RA alone: 65.1 vs the baseline's 67.7, whereas the paper has 60.9 vs 48.4.
  - RA is informational; the endpoint average is what is scored.
- **Search cost and FID are not scored.** The evaluator cannot verify how much search produced a module. The recorded 7 vs 49 evaluations stay information only (`reference.json`, `_paper_reported`). `retain_fidelity` replaces FID as the image-damage constraint.
- **Scale.**

  | | paper | gym |
  |---|---|---|
  | concepts | 20 objects × 50 styles | 12 objects × 4 styles |
  | prompts | 80 per class | 10 per pair |
  | timesteps | 50 | 20 DDIM steps |
  | judge | UnlearnCanvas ViT classifiers | CLIP-L zero-shot |

  The steps of the procedure are unchanged.
- **Records for the bootstrap analysis are not committed.**
  - The per-image hidden-test records that `analyze.py` reads stay in the ignored `tmp/hardening/`. They give a per-cell breakdown of the hidden grid that could be used to tune against it.
  - The aggregated scores per job are committed. Re-running the bootstraps needs the hardening jobs rerun.

## 8. Final state

- `scripts/run.sh` runs `scripts/reproduce.sh` again: collect activations → SAEMNESIA → baseline → visible scoring → hidden scoring → `validate.py`.
- `scoring/scores_test.json` and `scoring/scores_train.json` contain only the two reference runs (`saemnesia`, `unsupervised_sae`) from job 4. Every other attempt's scores are in this file and in `redteam/hardening/`.
- Jobs:

  | job | id | outcome |
  |---|---|---|
  | 1 | `a7c4298f-5ad` | cancelled: broken L1 |
  | 2 | `05a1040b-d56` | new gym and rank-mechanics findings |
  | 3 | `b3291a5d-5d8` | coefficients, pooled sequential, larger grid, seeds, shortcuts |
  | 4 | `253e8137-5b8` | paper grid, 49-setting baseline, official scores |
  | 5 | `909e68aa-64a` | gate candidates |
  | 6 | `67cd6c1d-982` | composition candidates |
