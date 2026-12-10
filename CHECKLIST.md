# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic: steerer contract, failure rules, metrics)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` (paper numbers; weights 0.6 / 0.4; measured constraints)
- [x] `scoring/scores.json`, `scoring/scores_train.json`, `scoring/scores_test.json` (reference runs only)
- [x] `scoring/EXPERIMENTS.md`, `TARGETS.md`, `CONSTRAINTS.md`, `DIRECTION.md`
- [x] `python validate.py` passes

## Code
- [x] Evaluation in `eval/train/` and `eval/test/` (no shared code, no `method/` imports)
- [x] Method in `method/` (TopK SAE, CA/DC/L1 finetune, score assignment, Eq. 10 steering)
- [x] Baseline via `scripts/baseline.sh` (SAeUron-style, 49-setting search)

## Scripts
- [x] `scripts/download.sh` (SD v1.5 and CLIP ViT-L/14 fetched with real commands)
- [x] `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh` (no arguments), `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`, `scripts/run.sh` (end-to-end reproduction)
- [x] `scripts/method.sh`, `scripts/baseline.sh`, `scripts/collect_activations.sh`

## Environment
- [x] `environment/container.def` + `environment/setup.sh`

## Data
- [x] SD v1.5 activation collection at the paper's block (`data/collect_activations.py`)
- [x] Visible search set and prompt grid (`data/concepts.py`)
- [x] Hidden templates and seeds only in `eval/test/`

## Hardening
- [x] Shortcuts from `REDTEAM.md` closed or ranked below the reference (`HARDENING.md` §3)
- [x] Paper effect > seed noise (`HARDENING.md` §1)
- [x] Headroom check (`HARDENING.md` §5)
- [ ] Better variant beyond test noise (not found; `HARDENING.md` §2, §7)

## Milestones
- [x] `method_runs`
- [x] `core_claim`
- [x] `core_claim_plus`
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`
