# Research Direction

## Research Problem

The task is to erase concepts from a pretrained text-to-image diffusion model
at inference time by editing its internal activations. A requested object
should disappear while every other object, every style, and the general image
should stay as they were. Erasure must also compose: several objects removed at
once.

## Core Contribution Scope

Work stays within interpretable, activation-space concept localization and
steering. The central question is how to find a representation in which a
concept occupies a small, identifiable part of the activations, so that an edit
removes the concept and leaves other concepts alone.

## In Bounds

- Changes to how concepts are localized, for example:
  - sparse dictionary architecture and training;
  - supervision;
  - concept-to-unit assignment;
  - decorrelation.
- Changes to how the edit is applied, for example:
  - gating;
  - scaling;
  - per-step behaviour;
  - composition of several erasures.
- Changes to how hyperparameters are chosen on visible data.

## Out of Bounds

- Fine-tuning or replacing the generator's weights.
- Editing prompts or text embeddings outside the hooked block.
- Classifier-guided or judge-aware generation.
- Interventions that do not use the hooked activations: for example, collapsing
  the block output to a fixed image, or encoding the erase mask into a trigger
  that the judge reacts to.
- Changing the evaluator, the concept lists or the generator settings.
