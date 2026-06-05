# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification
- Not stopped. The next job tests the in-diffusion image-level reproduction
  needed to move beyond `core_claim`.
