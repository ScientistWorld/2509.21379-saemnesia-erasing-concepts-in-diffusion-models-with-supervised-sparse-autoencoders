# Design Notes

## Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` for slice mixups, score-file mixups, hardcoded method defaults, and method enumeration.
- Reviewed `eval/train/` and `eval/test/` for cross-import leakage and method imports. The evaluators remain artifact-based and do not call `method/`.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test shell entrypoints.
- Grepped for forbidden paper-agreement metric names. No metric with a nonzero coefficient is based on matching published values.

## Changes

- Added robust companion metrics to both train and test activation evaluators:
  - `robust_unlearning_accuracy`
  - `robust_in_domain_retain_accuracy`
  - `robust_cross_domain_retain_accuracy`
  - `robust_sequential_unlearning_accuracy`
  - `robust_sequential_retain_accuracy`
- Added robust companion metrics to both train and test image evaluators using CLIP logit margins.
- Updated `scoring/reference.json` so every metric has `higher_is_better`, `coefficient`, and `description`.
- Added the robust metrics to the relevant existing experiments in `scoring/reference.json`.
- Fixed a train/test usability weakness: train evaluators now write artifact-path metadata into `scores_train.json`, and `scripts/evaluate_test.sh` prefers that metadata before falling back to `outputs/<method>/...` reconstruction. This helps future methods evaluated from custom artifact paths still get held-out scoring.

## Runtime Concerns For Next Iteration

- The new robust metrics use fixed margins: `0.05` relative squared-distance margin for activation prototypes and `0.02` CLIP cosine-logit margin for images. The runner should check that these are not saturated at all-zero or all-100 on the current reproduction.
- The image held-out evaluator still loads CLIP and scores images directly. This matches the existing interface but is heavier than pure artifact re-scoring; watch runtime on the runner.
- The activation test split is a deterministic 50/50 label-stratified split over the existing evaluation samples. If any future dataset has very few examples per object after prompt aggregation, train/test variance may be high.
- I did not run Python evaluators, model inference, JSON tooling, or any experiments in this design-only pass.
