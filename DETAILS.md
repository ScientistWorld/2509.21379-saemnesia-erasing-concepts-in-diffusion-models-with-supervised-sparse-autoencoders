# SAEMNESIA gym: details

**Paper:** SAEMNESIA, supervised sparse autoencoders for concept erasure in
diffusion models (arXiv 2509.21379, `paper/`).

**Task.** Erase object concepts from Stable Diffusion v1.5 at inference time by
editing the activations of one U-Net block, `up_blocks.1.attentions.1`. Erasure
must leave other objects, styles and image fidelity intact.

## Where to read

| topic | file |
|---|---|
| short overview | `briefing/overview.md` |
| the problem, without the method | `briefing/problem.md` |
| submission contract, failure rules, metrics, ranking | `briefing/evaluation.md` |
| the reference implementation, its choices and the baseline | `briefing/method.md` |
| what each experiment establishes | `scoring/EXPERIMENTS.md` |
| scored targets and paper scale | `scoring/TARGETS.md` |
| constraints and direction | `scoring/CONSTRAINTS.md`, `scoring/DIRECTION.md` |
| results and deviations from the paper | `PROGRESS.md` |
| audit of the old gym | `REDTEAM.md` |
| how the gym was hardened, with before/after scores | `HARDENING.md` |

## Layout

- `data/`: concept lists, prompt grid, visible search set, activation collection.
  Large fetched files go in `data/downloads/` (gitignored).
- `method/`: SAE, training, assignment, steering and the export of the steering module.
- `eval/train/`, `eval/test/`: visible and hidden evaluators (separate code).
- `scripts/`:
  - `download.sh`: fetches the models (needs internet);
  - `run.sh` → `reproduce.sh`: the full pipeline;
  - `evaluate_train.sh`, `evaluate_test.sh`: rescore every `outputs/*/steerer.pt`.
- `scoring/`: `reference.json` (paper numbers, weights, coefficients) and the score files.
- `redteam/`: the old-gym audit runs; `redteam/hardening/` holds the hardening runs and analysis.

## Headline numbers (hidden test)

- **Object unlearning avg:** SAEMNESIA 90.4 vs baseline 84.0. Paper: 91.51 vs 82.29.
- **9-object sequential final avg:** 77.7 vs 74.1. Paper: 76.65 vs 56.2.

Details and seed noise are in `PROGRESS.md` and `HARDENING.md`.
