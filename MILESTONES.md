# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Stopping at `core_claim_plus`: the reusable scaled research gym is packaged,
  validated, and covers the central single-object claim plus a sequential
  cumulative-removal setting. Full Stable Diffusion/UnlearnCanvas reproduction
  remains a higher-fidelity extension beyond this compact environment.
