# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-05 04:47] - core_claim_plus
- Implemented SAEMNESIA's TopK SAE pretraining, score-based concept-latent assignment, supervised CA/DC/L1 fine-tuning, and single-latent steering.
- Ran the scaled object unlearning benchmark and a cumulative sequential-unlearning stress test.
- SAEMNESIA outperformed the unsupervised SAE baseline on both scored experiments while using one latent and seven steering evaluations per concept.

### [2026-06-05 04:58] - method_runs
- Continuing audit found that the prior `core_claim_plus` evidence used only synthetic activation vectors, which is not faithful enough to the diffusion-model setting of the paper.
- Added a real-diffusion activation extraction path for a public tiny Stable Diffusion pipeline and set the current milestone back to `method_runs` until that job completes successfully.
