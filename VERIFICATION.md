# Verification Report

## Initial Assessment

The workspace entered final verification with a claimed `core_claim_plus`
history, although `MILESTONES.md` and `action.yaml` still reflected a stale
conservative rerun state. The latest submitted focused job completed
successfully, current scores are generated artifacts rather than paper values,
and the implementation is recognizable as the paper's actual algorithm at
reduced scale.

## Issues Found

- **Minor:** `MILESTONES.md`, `CHECKLIST.md`, `PROGRESS.md`, and `action.yaml`
  were stale after the focused rerun and still described a pending
  `method_runs` submission.
- **Minor:** `briefing/evaluation.md` and `scoring/CONSTRAINTS.md` used a small
  amount of implementation-facing vocabulary in method-agnostic guidance.
- **Known limitation:** The official activation-only diffusion aggregate still
  trails the unsupervised baseline, although synthetic object, synthetic
  sequential, and tiny-diffusion image-level experiments support the claim.

## Fixes Applied

- Restored the final milestone state to `core_claim_plus` consistently across
  `MILESTONES.md`, `CHECKLIST.md`, and `action.yaml`.
- Updated `PROGRESS.md` and this report to document the focused rerun and the
  remaining activation-benchmark limitation.
- Reworded method-agnostic evaluation and constraint text to describe the
  problem and artifact contract without referencing method internals.
- Verified `scripts/download.sh` has no `shared/` dependency and confirmed the
  Hugging Face model endpoints resolve to HTTP 200.
- Verified `eval/` does not import `method/`, train/test evaluators enumerate
  methods, and `python validate.py --compare` passes.

## Final Judgment

The workspace is ready for gym use. Improve-mode agents can build on the
working method implementation and from-scratch agents can use the problem,
data, evaluation, constraints, and targets without importing from `method/`.
The benchmark is meaningful but scaled: it validates the core computation and
benefit/constraint tradeoff on multiple compact settings, while leaving the
full SD v1.5 UnlearnCanvas reproduction and stronger activation-only results as
future work.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled tiny-diffusion and synthetic benchmarks, not full SD
  v1.5 UnlearnCanvas reproduction.
