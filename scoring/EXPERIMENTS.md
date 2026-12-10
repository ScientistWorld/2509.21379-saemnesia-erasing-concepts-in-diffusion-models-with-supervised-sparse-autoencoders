# Experiment Overview

Both experiments score one submitted inference-time steering module plugged
into Stable Diffusion v1.5. The evaluator generates every image itself and
judges it with a fixed zero-shot CLIP classifier. The hidden test uses prompt
wordings and seeds that methods never see.

## object_unlearning

Can one requested object be removed from generated images while everything
else the model can draw stays intact?

- Each of 12 objects is erased in turn.
- Images of the erased object should stop showing it (unlearning accuracy).
- Images of the other 11 objects should still show their object (in-domain
  retention).
- All images should keep their artistic style (cross-domain retention).

Two constraints guard against trivial gains:
- **Fidelity:** images of untouched objects should stay close to what the
  unmodified model draws.
- **Locality:** the change made to the model's activations should be
  concentrated in a low-dimensional, interpretable direction rather than spread
  across the representation.

## sequential_object_unlearning

Does erasure keep working as more and more objects are removed at once?

- Nine objects are erased cumulatively, one more per step.
- At every step, everything erased so far should stay erased while the
  remaining objects and all styles are still drawn faithfully.
- Scores are averaged over the nine steps.
- The endpoint, with all nine erased, is also reported because the paper
  reports it.
