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

## Results

No compute job has completed yet. The next submitted job runs
`scripts/reproduce.sh` to generate scores for the baseline and SAEMNESIA method.

## Remaining

- Run the reproduction inside the container with dependencies installed.
- Inspect `scoring/scores.json` and compare against the reference contract.
- If the method runs but the primary result is weak, tune the scaled experiment
  without changing the SAEMNESIA algorithm.

## Issues

- The paper markdown does not specify exact SAE expansion factor, TopK value,
  optimizer, batch size, or epoch counts. The reproduction uses documented
  scaled choices in `method/saemnesia.py`.
- Full UnlearnCanvas plus Stable Diffusion activation extraction is too large
  for the first job, so the current environment uses a deterministic activation
  substitute.

## Deviations from Paper

- Paper data: Stable Diffusion v1.5 cross-attention activations from
  UnlearnCanvas object/style prompts across 50 denoising steps.
- Reproduction data: deterministic synthetic activation vectors with object and
  style labels.
- Reason: first-turn reproduction needs a portable, non-internet compute job and
  avoids downloading large diffusion models/datasets before verifying the
  algorithmic pipeline.
- Algorithm preserved: TopK SAE, two-phase training, score-based assignments,
  CA/DC/L1 supervised objective, and single-latent negative steering are
  implemented directly.
