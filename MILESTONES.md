# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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
