# Evaluation Protocol

Evaluation reads method artifacts from `outputs/<method>/artifacts.npz` and
writes `scoring/scores.json`. The evaluator is method-agnostic and imports only
from `eval/` and `data/`.

The main experiment is `diffusion_activation_unlearning`. It measures:

- `unlearning_accuracy`: target-object samples should no longer be classified as
  the removed object.
- `in_domain_retain_accuracy`: samples from non-target objects should keep their
  original object labels.
- `cross_domain_retain_accuracy`: style labels should be preserved.
- `avg_score`: mean of the three accuracy metrics above.
- `centralization_gap`: separation between the strongest and second-strongest
  concept-associated latent scores.
- `latents_per_concept`: number of steered latents needed per removed concept.
- `search_evaluations`: number of steering hyperparameter evaluations required.

The secondary experiment is `diffusion_activation_sequential_unlearning`, which
applies cumulative object removals and measures sequential unlearning accuracy,
retention, style/domain preservation, locality, and search cost.

The paper's full benchmark uses UnlearnCanvas ViT classifiers and FID on images.
This workspace uses prototype classification on prompt-level aggregates of U-Net
cross-attention activations as a scaled, portable substitute, while preserving
the benefit and constraint structure: successful unlearning must be accompanied
by retention, centralized/localized concept steering, and small search cost.
