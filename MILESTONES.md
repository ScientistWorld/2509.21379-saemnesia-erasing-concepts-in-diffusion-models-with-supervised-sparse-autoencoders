# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped.
