# Progress

## What Works

- **Data** (`data/`). `concepts.py` defines the 12 objects, 4 styles, prompt
  templates, seeds and the visible search set. `collect_activations.py` hooks
  `up_blocks.1.attentions.1` of SD v1.5 during DDIM generation and stores
  labeled activations (480 training and 144 validation images, 20 steps, 32
  positions per step).
- **Method** (`method/`), SAEMNESIA as in the paper:
  - TopK SAE pretraining (5120 latents, k = 32, AuxK);
  - supervised finetuning with CA, DC and L1 losses (β = 3, γ = 0.1, λ = 0.01);
  - score-function concept assignment (Eq. 4);
  - single-latent steering (Eq. 10);
  - a 7-value multiplier search on visible images.

  Output: `outputs/saemnesia/steerer.pt`.
- **Baseline** (`scripts/baseline.sh`): a SAeUron-style unsupervised SAE. It
  steers the top-k scoring latents per step and searches k × multiplier, 49
  settings per concept. Output: `outputs/unsupervised_sae/steerer.pt`.
- **Evaluation** (`eval/train`, `eval/test`, separate code):
  - the evaluator renders every image itself with the submitted module plugged
    in, and judges it with pinned CLIP ViT-L/14;
  - it measures fidelity and edit locality;
  - any failure gives 0 on every metric.

  The hidden grid uses templates and seeds that no method sees.
- **Pipeline:** `scripts/run.sh` → `scripts/reproduce.sh` runs everything end
  to end, about 1.5 h on one H100.

## Results (hidden test, `scoring/scores_test.json`)

| | SAEMNESIA | SAeUron-style baseline | paper SAEMNESIA / SAeUron |
|---|---|---|---|
| object avg (UA / IRA / CRA) | **90.4** (88.5 / 96.4 / 86.4) | 84.0 (66.1 / 98.1 / 87.6) | 91.51 / 82.29 |
| retain fidelity / edit locality | 92.3 / 100 | 92.8 / 63.8 | — |
| sequential final avg (UA / RA, 9 objects) | **77.7** (90.3 / 65.1) | 74.1 (80.6 / 67.7) | 76.65 (92.4 / 60.9) / 56.2 (64.0 / 48.4) |
| sequential pooled avg / fidelity | 85.2 / 82.9 | 75.2 / 79.5 | — |
| search evaluations per concept (not scored) | 7 | 49 | 7 / 210 |

On the visible grid (`scoring/scores_train.json` = `scores.json`), SAEMNESIA
scores 91.6 / 82.3 and the baseline 83.3 / 71.7. Seed noise over 4 SAE seeds:
object avg 87.5–90.4, final avg 77.7–79.4. The baseline at 2 seeds scores
82.6–84.0 and 74.1–76.0.

## Remaining

- Sequential endpoint retention is below the baseline: 65.1 vs 67.7.
- No better variant beats the reference beyond test noise (`HARDENING.md` §2).
- Paper experiments not reproduced: adversarial attacks, I2P nudity, k-NN
  centralization, FID.

## Deviations from Paper

| | paper | this gym |
|---|---|---|
| concepts | UnlearnCanvas, 20 objects × 50 styles | 12 objects × 4 styles |
| training prompts | 80 per class | 10 per object/style pair |
| timesteps | 50 | 20 DDIM steps |
| judge | UnlearnCanvas ViT classifiers | CLIP ViT-L/14 zero-shot |
| SAE | 5120-latent TopK SAE | the same, on fewer activations |
| baseline search | 210 settings | 49 settings (k ∈ {1..64} × 7 multipliers) |

- The algorithm, losses, hyperparameters, block, assignment rule, steering rule
  and multiplier grid follow the paper.
- The L1 normalisation is not specified in the paper. It was chosen on the
  visible search score (`briefing/method.md`).

## History

- Iterations 1–10 built an older gym on a random-weight tiny SD plus synthetic
  benchmarks. `REDTEAM.md` showed it did not reward better methods.
- The hardening iteration (jobs 1–6, 2026-12-10) rebuilt the gym on SD v1.5.
  `HARDENING.md` covers it.
