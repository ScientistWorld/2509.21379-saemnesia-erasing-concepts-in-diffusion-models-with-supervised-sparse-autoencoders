# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped. The next job tests the in-diffusion image-level reproduction
  needed for a stricter `core_claim`.
