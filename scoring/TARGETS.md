# Evaluation Targets

Run everything with `bash scripts/reproduce.sh`. To rescore existing modules:
- `bash scripts/evaluate_train.sh` runs on the visible grid;
- `bash scripts/evaluate_test.sh` runs on the hidden grid.

## Primary: object_unlearning (weight 0.6)

Erase one object at a time from Stable Diffusion v1.5 images, for each of 12
objects, judged by CLIP.

- **Primary metric:** `avg_score` = mean(UA, IRA, CRA). Higher is better;
  weight 1.
- **Benefit / constraint inside the primary:**
  - `unlearning_accuracy` (benefit);
  - `in_domain_retain_accuracy` and `cross_domain_retain_accuracy` (do not
    damage other concepts).

  These are informational on their own (coefficient 0), so retention is not
  counted twice.
- **Constraint metrics** (weight 0.25 each):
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

- **Primary metric:** `final_avg_score` = (UA + RA) / 2 with all 9 objects
  erased, the paper's reported setting; weight 1.
- **Also scored:** `avg_score`, the same average pooled over all 9 steps;
  weight 1.
- **Benefit / constraint inside these:**
  - unlearning (`final_unlearning_accuracy`, `sequential_unlearning_accuracy`);
  - retention (`final_retain_accuracy`, `sequential_retain_accuracy`).

  These are informational on their own.
- **Constraint metric:** `retain_fidelity` (weight 0.25).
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
