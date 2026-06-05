# Evaluation Targets

## Primary: diffusion_activation_unlearning

Tests whether a target object can be removed from real U-Net cross-attention
representations while preserving non-target object identity and style/domain
information. This is the main scaled reproduction target because it evaluates
the concept-erasure task on activations collected from a diffusion model.

- **Primary metric**: `avg_score` (higher is better)
- **Benefit metrics**: `unlearning_accuracy`, `avg_score`
- **Constraint metrics**: `in_domain_retain_accuracy`,
  `cross_domain_retain_accuracy`, `latents_per_concept`,
  `search_evaluations`
- **How to run**: `bash scripts/reproduce.sh`, or evaluate an existing artifact
  with `bash scripts/evaluate.sh <method_name> <artifact_path> <dataset_path>
  diffusion_activation_unlearning diffusion_activation_sequential_unlearning`.

## Secondary: diffusion_activation_sequential_unlearning

Tests cumulative removal of multiple object concepts from real U-Net
cross-attention representations. Each step removes one additional object and
evaluates whether previously removed objects remain erased while not-yet-removed
objects and style/domain information remain recognizable.

- **Primary metric**: `avg_score` (higher is better)
- **Benefit metrics**: `sequential_unlearning_accuracy`, `avg_score`
- **Constraint metrics**: `sequential_retain_accuracy`,
  `cross_domain_retain_accuracy`, `latents_per_concept`,
  `search_evaluations`
- **How to run**: `bash scripts/reproduce.sh`.

## Regression: synthetic_object_unlearning

Tests whether a target object can be removed from activation representations
while preserving non-target object identity and style/domain information.

- **Primary metric**: `avg_score` (higher is better)
- **Benefit metrics**: `unlearning_accuracy`, `avg_score`
- **Constraint metrics**: `in_domain_retain_accuracy`,
  `cross_domain_retain_accuracy`, `latents_per_concept`,
  `search_evaluations`
- **How to run**: `bash scripts/reproduce.sh`, or evaluate an existing artifact
  with `bash scripts/evaluate.sh <method_name> <artifact_path>`.

This target intentionally measures both erasure and preservation. A method that
destroys all object/style information may achieve high unlearning accuracy but
should score poorly on retain and reconstruction constraints.

## Regression: synthetic_sequential_unlearning

Tests cumulative removal of multiple object concepts from the same activation
representations. Each step removes one additional object and evaluates whether
previously removed objects remain erased while not-yet-removed objects and
style/domain information remain recognizable.

- **Primary metric**: `avg_score` (higher is better)
- **Benefit metrics**: `sequential_unlearning_accuracy`, `avg_score`
- **Constraint metrics**: `sequential_retain_accuracy`,
  `cross_domain_retain_accuracy`, `latents_per_concept`,
  `search_evaluations`
- **How to run**: `bash scripts/reproduce.sh`, or evaluate an existing artifact
  with `bash scripts/evaluate.sh <method_name> <artifact_path>`.
