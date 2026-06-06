# Progress

## What Works

- Read the SAEMNESIA paper and extracted the core algorithm and reported metrics.
- Implemented a scaled SAEMNESIA reproduction: TopK SAE pretraining,
  score-based concept-latent assignment, supervised CA/DC/L1 fine-tuning, and
  single-latent steering.
- Implemented an unsupervised SAE baseline that steers multiple top-scoring
  latents per concept.
- Added a method-agnostic evaluator that reads artifacts and writes
  `scoring/scores.json`.
- `python validate.py --reference-only` passes.
- CPU job `5c96b9a5-705` completed the full `scripts/reproduce.sh` path.
- CPU job `4af9f542-442` completed after correcting the steering threshold and
  multiplier selection. The scaled benchmark now supports the paper's core
  claim: supervised concept-latent centralization plus single-latent steering
  outperforms the unsupervised SAE baseline while preserving retention and
  requiring fewer search evaluations.
- CPU job `ebd0a5fc-230` completed the expanded scoring suite, including the
  cumulative sequential-unlearning stress test.
- `python validate.py --compare` passes with both scored experiments.
- Continuing audit on 2026-06-05 found that the prior benchmark was a useful
  algorithmic smoke test but not enough to justify `core_claim_plus`, because
  it did not extract activations from an actual diffusion U-Net.
- Added a scaled real-diffusion activation path using
  `diffusers/tiny-stable-diffusion-torch`: `data/diffusion_activations.py`
  hooks a U-Net cross-attention module, stores object/style-labeled
  activations, and reuses the existing method-independent evaluator.
- Added hook-based tiny Stable Diffusion image generation:
  `method/diffusion_generate.py` applies SAE steering inside a U-Net
  cross-attention module during denoising, and `eval/evaluate_images.py` scores
  generated images with a fixed local CLIP classifier.
- GPU job `0f3c6e7e-cec` completed the full end-to-end `scripts/reproduce.sh`
  suite and `python validate.py --compare` passes with all five implemented
  experiments in `scoring/scores.json`.
- Independent audit on 2026-06-06 confirmed the method implementation is
  recognizable as SAEMNESIA. A focused follow-up diffusion job completed, and
  final verification kept the milestone at `core_claim_plus` because the
  synthetic and image-level experiments support the claim while the weaker
  activation aggregate is documented rather than hidden.

## Results

Completed job `5c96b9a5-705`:

- `unsupervised_sae`: UA 84.03, IRA 97.71, CRA 82.12, Avg 87.95.
- `saemnesia_synthetic`: UA 45.66, IRA 100.00, CRA 93.66, Avg 79.77.
- SAEMNESIA centralization was strong (`centralization_gap` 0.212 vs. baseline
  0.038) and used one latent with seven search evaluations, but the steering was
  too weak to erase target objects reliably.

Completed job `4af9f542-442`:

- `unsupervised_sae`: UA 99.65, IRA 94.51, CRA 78.44, Avg 90.87.
- `saemnesia_synthetic`: UA 100.00, IRA 99.83, CRA 94.44, Avg 98.09.
- SAEMNESIA still uses one latent and seven search evaluations, while the
  baseline uses three latents per concept and 21 validation evaluations in this
  scaled setup.

Completed job `ebd0a5fc-230`:

- `synthetic_object_unlearning` matched the prior successful run: SAEMNESIA Avg
  98.09 versus baseline Avg 90.87.
- `synthetic_sequential_unlearning`: SAEMNESIA sequential UA 100.00, sequential
  retain 100.00, CRA 80.35, Avg 93.45.
- `synthetic_sequential_unlearning`: baseline sequential UA 99.86, sequential
  retain 88.50, CRA 46.12, Avg 78.16.
- SAEMNESIA preserved the locality and search constraints in the sequential
  experiment: one latent per concept and seven validation search evaluations.

Completed job `e277c33d-610`:

- Real tiny Stable Diffusion activation extraction, baseline training,
  SAEMNESIA training, and validation all completed in the container.
- `diffusion_activation_unlearning`: SAEMNESIA Avg 62.34 versus baseline Avg
  61.11, with one latent per concept and seven search evaluations versus the
  baseline's three latents and 21 evaluations.
- `diffusion_activation_sequential_unlearning`: SAEMNESIA Avg 69.58 versus
  baseline Avg 68.29, again with the lower locality/search cost.
- The result is a real method run on diffusion activations, but object
  retention and style retention were too weak to treat as a robust core-claim
  reproduction. The next job uses prompt-level aggregation for evaluation and
  prefers the paper's `up.1.1`-analogue cross-attention block.

Completed job `61a96657-264`:

- Re-ran the real tiny Stable Diffusion benchmark with prompt-level evaluation
  aggregation and the `up.1.1`-analogue cross-attention block.
- `diffusion_activation_unlearning`: SAEMNESIA Avg 72.22 versus baseline Avg
  62.15. It used one latent per concept and seven search evaluations, while
  the baseline used three latents and 21 evaluations.
- `diffusion_activation_sequential_unlearning`: SAEMNESIA Avg 74.31 versus
  baseline Avg 68.29 with the same locality/search advantage.
- This supports the paper's central claim in a scaled real-diffusion activation
  setting: supervised SAE concept assignment enables more targeted concept
  erasure than the unsupervised SAE baseline.

Failed job `dcc1b786-dba`:

- The run completed tiny-diffusion activation extraction, baseline activation
  scoring, SAEMNESIA activation training, and baseline image generation.
- The image evaluator crashed before scoring generated images because the
  installed Transformers version returns structured CLIP feature outputs from
  `get_text_features`/`get_image_features` rather than raw tensors.
- The same run also showed a fine-tuning loss regression: SAEMNESIA activation
  Avg fell to 56.08 versus the baseline's 61.46.

Completed job `860fbb99-dee`:

- The CLIP evaluator fix worked and the job completed the full image-level
  pipeline.
- `tiny_diffusion_image_unlearning`: SAEMNESIA Avg 57.99 versus baseline Avg
  48.61. SAEMNESIA reached 100.00 object-erasure accuracy versus 75.00 for the
  unsupervised baseline, with equal in-domain retention and slightly higher
  style retention.
- The same run still regressed on activation aggregation: SAEMNESIA Avg 60.42
  versus baseline Avg 61.46 for `diffusion_activation_unlearning`.

Completed job `dab41b3f-edf`:

- The full diffusion activation plus hook-based image benchmark completed after
  restoring pre-activation L1.
- `tiny_diffusion_image_unlearning` remained positive: SAEMNESIA Avg 57.99
  versus baseline Avg 48.61.
- `diffusion_activation_unlearning` remained slightly below the baseline in
  the latest scored run: SAEMNESIA Avg 60.59 versus baseline Avg 61.46, though
  SAEMNESIA still used one latent and seven search evaluations versus three
  latents and 21 evaluations for the baseline.

Completed job `0f3c6e7e-cec`:

- Ran the full end-to-end reproduction suite through `scripts/run.sh`, which
  now delegates to `scripts/reproduce.sh`.
- `synthetic_object_unlearning`: SAEMNESIA Avg 98.09 versus baseline Avg 90.87,
  with one latent and seven search evaluations versus three latents and 21
  evaluations.
- `synthetic_sequential_unlearning`: SAEMNESIA Avg 93.45 versus baseline Avg
  78.16, again with the lower locality/search cost.
- `tiny_diffusion_image_unlearning`: SAEMNESIA Avg 57.99 versus baseline Avg
  48.61, with 100.00 target-object erasure versus 75.00 for the baseline.
- The latest real-diffusion activation aggregate remains the main limitation:
  SAEMNESIA Avg 60.59 versus baseline Avg 61.46 for single-target activation
  unlearning, and 58.04 versus 64.76 for sequential activation unlearning.
- Current milestone is `core_claim_plus`: the method's core computation is
  reproduced and supports the claim across synthetic object, synthetic
  sequential, and image-level tiny-diffusion settings, but not across the full
  real-activation score suite.

## Remaining

- Higher-fidelity future work should replace the tiny public pipeline with
  Stable Diffusion v1.5 cross-attention activations from UnlearnCanvas and
  reproduce more paper tables.
- Improve the scaled real-diffusion activation benchmark, where the current
  prompt-level aggregate does not consistently favor SAEMNESIA despite positive
  image-level and synthetic results.

## Issues

- The latest checked-in diffusion activation scores trail the baseline on the
  aggregate activation-only benchmarks. The synthetic and tiny-diffusion
  image-level experiments support the core claim, and the activation shortfall
  is retained in `scores.json` as a hard target for future agents.
- The paper markdown does not specify exact SAE expansion factor, TopK value,
  optimizer, batch size, or epoch counts. The reproduction uses documented
  scaled choices in `method/saemnesia.py`.
- Full UnlearnCanvas plus Stable Diffusion v1.5 extraction is larger than the
  first validated run. The current iteration adds a public tiny Stable
  Diffusion activation benchmark as an intermediate scale step.
- First real-activation job scored each spatial vector independently, which
  made background patches dominate retention. The evaluator now aggregates
  vectors by prompt/image ID when the dataset provides `test_prompt_id`.
- Job `dcc1b786-dba` exposed a Transformers 5 CLIP API compatibility issue in
  the image evaluator; the evaluator now extracts tensors from both legacy
  tensor returns and structured model outputs.
- Job `860fbb99-dee` confirmed the image evaluator and generation pipeline run
  end-to-end, but it also confirmed that TopK-latent L1 in fine-tuning weakens
  the real-activation reproduction. The method now uses pre-activation L1 as in
  the earlier successful run.
- Job `dab41b3f-edf` showed that restoring pre-activation L1 was not sufficient
  to recover the earlier 72.22 activation Avg in the current full diffusion
  pipeline. The reproducible image-level benchmark remains positive, and the
  activation shortfall is retained in `scores.json` rather than hidden.
- Job `0f3c6e7e-cec` refreshed all implemented scores in one file. The synthetic
  and image-level experiments support the claim; the real-activation aggregate
  is the main unresolved gap and is not hidden or replaced by paper values.
- The tiny diffusion model is much less semantically capable than SD v1.5, so
  the reproduced scores should be interpreted as a scaled validation of the
  algorithm and evaluation environment, not an attempt to match the paper's
  absolute UnlearnCanvas numbers.
- Initial steering used the concept mean as the activation threshold. The paper
  thresholds on the overall validation mean and uses the concept mean for
  normalization; this was fixed before job `4af9f542-442`.

## Deviations from Paper

- Paper data: Stable Diffusion v1.5 cross-attention activations from
  UnlearnCanvas object/style prompts across 50 denoising steps.
- Current synthetic regression data: deterministic synthetic activation vectors
  with object and style labels.
- Current real-activation data: U-Net cross-attention vectors from the public
  `diffusers/tiny-stable-diffusion-torch` pipeline with object/style prompts.
- Reason: the tiny pipeline keeps the diffusion activation procedure intact
  while fitting the available compute and download budget; full SD v1.5 remains
  a higher-fidelity extension.
- Algorithm preserved: TopK SAE, two-phase training, score-based assignments,
  CA/DC/L1 supervised objective, and single-latent negative steering are
  implemented directly.
