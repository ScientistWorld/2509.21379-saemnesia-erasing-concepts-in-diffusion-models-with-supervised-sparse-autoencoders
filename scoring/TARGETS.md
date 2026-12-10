# Evaluation Targets

Run everything with `bash scripts/reproduce.sh`. To rescore existing modules:
- `bash scripts/evaluate_train.sh` runs on the visible grid;
- `bash scripts/evaluate_test.sh` runs on the hidden grid.

## Primary: object_unlearning (weight 0.6)

Erase one object at a time from Stable Diffusion v1.5 images, for each of 12
objects, judged by CLIP.

- **Primary metric:** `avg_score` = mean(UA, IRA, CRA). Higher is better.
- **Benefit metrics:** `unlearning_accuracy`.
- **Constraint metrics:**
  - `in_domain_retain_accuracy` and `cross_domain_retain_accuracy`: do not
    damage other concepts;
  - `retain_fidelity`: untouched images stay close to the unmodified model;
  - `edit_locality`: the activation edit is low-dimensional.
- **Paper scale** (UnlearnCanvas, Table 1):
  - SAEMNESIA: 94.65 / 91.39 / 88.48, avg 91.51;
  - SAeUron: 87.16 / 85.57 / 74.14, avg 82.29.
- **Claim reproduced:** the supervised single-latent method beats the
  unsupervised multi-latent baseline on avg_score and does not lose on the
  constraints.

## Secondary: sequential_object_unlearning (weight 0.4)

Erase 9 objects cumulatively.

- **Primary metric:** `avg_score` = mean of step-averaged unlearning and
  step-averaged retention.
- **Benefit metrics:** `sequential_unlearning_accuracy` and
  `final_unlearning_accuracy`.
- **Constraint metrics:** `sequential_retain_accuracy`,
  `final_retain_accuracy` and `retain_fidelity`.
- **Paper scale** (Table 2, 9 objects):
  - SAEMNESIA: UA 92.4 / RA 60.9;
  - SAeUron: UA 64.0 / RA 48.4.
- **Claim reproduced:** the supervised method keeps erasing as the erased set
  grows.

## Not scored

The paper's FID and search-cost numbers are kept under `_paper_reported` in
`reference.json`.
- **Search cost:** the reference pipeline records 7 evaluations per concept for
  SAEMNESIA and 21 for the baseline in `outputs/*/meta.json`. That is
  information only, because the evaluator cannot verify it from the submitted
  module.
- **FID:** not scored; `retain_fidelity` is the measured image-damage
  constraint instead.
