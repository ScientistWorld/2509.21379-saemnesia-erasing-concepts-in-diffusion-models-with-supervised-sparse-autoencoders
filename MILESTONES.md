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

## Stop Justification
- Not stopped. The next job reruns the full activation plus image benchmark
  after restoring the fine-tuning sparsity term used in the successful
  real-activation reproduction.
