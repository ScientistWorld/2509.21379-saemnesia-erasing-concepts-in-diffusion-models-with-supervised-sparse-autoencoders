# Verification Report (hardening iteration, 2026-12-10)

## Checks

- **Algorithm.** The code implements SAEMNESIA itself, not a surrogate:
  - TopK SAE pretraining with AuxK;
  - supervised finetuning with CA, signed DC and L1;
  - score-function assignment (Eq. 4);
  - single-latent steering (Eq. 10);
  - a search over the paper's 7-value multiplier grid.

  The chosen multipliers average −6.4; the paper's Table 3 gives −6.6.
- **Reproducibility.**
  - `scripts/run.sh` → `scripts/reproduce.sh` regenerates both reference modules and all three score files.
  - Re-scoring a module gives identical numbers.
  - Four SAE seeds give object avg 87.5–90.4 and final avg 77.7–79.4.
- **Separation.**
  - `eval/` does not import `method/`; `eval/train` and `eval/test` share no code.
  - `data/` does not depend on `method/`.
  - No method name is hardcoded in the evaluators.
- **Fresh clone.**
  - `scripts/download.sh` fetches SD v1.5 and CLIP ViT-L/14 with real, idempotent commands.
  - No committed code references `shared/`.
- **Scores.** `scoring/scores_test.json` and `scores_train.json` hold only the two reference runs. Every other attempt is reported in `HARDENING.md` and `redteam/hardening/`.
- **`python validate.py`** passes.

## Final Judgment

- Milestone: `core_claim_plus`.
  - Object unlearning beats the SAeUron-style baseline by about 7× the seed noise, and the measured constraints hold.
  - 9-object sequential unlearning beats it on final UA and on the endpoint average.
- Ready for gym use: yes.
- Confidence: medium-high for the ordering of methods.
- Known limitation: the test cannot resolve improvements smaller than about 0.9 rank units. No better variant tried in this iteration exceeded that.
