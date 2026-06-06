# Verification Report

## Initial Assessment

The workspace claimed `core_claim_plus`. That claim is justified: the code
implements the paper's actual SAEMNESIA procedure at reduced scale, including
TopK SAE pretraining, score-based concept assignment, supervised
concept-assignment/decorrelation fine-tuning, and single-concept steering. The
reported results support the claim on synthetic object unlearning, synthetic
sequential unlearning, and a tiny-diffusion image-level benchmark. The
real-diffusion activation benchmark remains weaker than the unsupervised
baseline and is documented as a limitation.

## Issues Found

- **Minor:** `reference.json` contained nonzero auxiliary robust and CLIP-margin
  metric definitions that were not present in the official `scores.json`.
  `validate.py` did not fail on `scores.json`, but this created an ambiguous
  scoring contract.
- **Minor:** The standard evaluator had been modified to emit those auxiliary
  metrics, while the existing verified official scores had not been regenerated.
  This could make future `scores.json` files drift from the current baseline.

## Fixes Applied

- Restored the standard evaluator outputs to the verified official metric set
  used by `scoring/scores.json`.
- Kept robust and CLIP-margin metric definitions in `reference.json` only as
  zero-coefficient auxiliary diagnostics so existing `scores_train.json` and
  `scores_test.json` remain valid without affecting gym ranking.
- Re-ran `python validate.py --compare`; all reference, score, train/test, and
  separation checks pass.
- Verified the Hugging Face download sources for the tiny Stable Diffusion
  pipeline and CLIP evaluator resolve with HTTP 200.

## Final Judgment

The workspace is ready for gym use. Improve-mode agents can build on a working
SAEMNESIA reproduction and from-scratch agents can use the method-agnostic
problem, data, evaluation, and scoring contract without importing from
`method/`. The benchmark is meaningful but scaled: the strongest evidence is
synthetic plus tiny-diffusion image-level, while the real-activation aggregate
is intentionally retained as a hard target rather than hidden.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled tiny-diffusion and synthetic benchmarks, not full SD
  v1.5 UnlearnCanvas reproduction.
