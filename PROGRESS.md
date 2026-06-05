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

## Remaining

- Higher-fidelity future work would replace the synthetic activation benchmark
  with Stable Diffusion v1.5 cross-attention activations from UnlearnCanvas and
  reproduce more paper tables.
- The current environment is complete enough for future agents to optimize the
  paper's problem family through `scripts/reproduce.sh` and
  `scripts/evaluate.sh`.

## Issues

- The paper markdown does not specify exact SAE expansion factor, TopK value,
  optimizer, batch size, or epoch counts. The reproduction uses documented
  scaled choices in `method/saemnesia.py`.
- Full UnlearnCanvas plus Stable Diffusion activation extraction is too large
  for the first job, so the current environment uses a deterministic activation
  substitute.
- Initial steering used the concept mean as the activation threshold. The paper
  thresholds on the overall validation mean and uses the concept mean for
  normalization; this was fixed before job `4af9f542-442`.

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
