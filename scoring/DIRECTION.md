# Research Direction

## Research Problem

This benchmark studies selective concept unlearning in generative-model
representations. The goal is to suppress a requested concept without degrading
unrelated concepts or domain/style information.

## Core Contribution Scope

Work should remain in the approach family of interpretable activation-space
concept localization and steering. The central question is how to produce
localized, controllable concept representations that can be edited with minimal
collateral damage.

## In Bounds

Scientists may change the sparse representation model, assignment strategy,
regularization, steering rule, training schedule, or concept-localization
procedure, as long as the method still operates through interpretable
activation-space control and produces evaluated image or activation artifacts.

## Out of Bounds

Replacing the problem with a generic supervised classifier is out of scope. So is
changing the dataset distribution, using a separate oracle that directly edits
labels, or bypassing activation-space concept localization entirely. The
evaluation should test concept unlearning through interpretable representation
control, not a different paradigm.
