# Scientist Constraints

## Data

Use the provided tiny-diffusion image and activation benchmarks with the default
object/style concepts, prompt templates, split sizes, local models, and hooked
U-Net cross-attention block. Do not add external data or regenerate the
benchmark with easier class separation. The paper's claim is about selective
concept removal under a fixed evaluation distribution, not about changing the
problem distribution.

## Evaluation

Report scores only through `scripts/evaluate.sh` and the metrics in
`scoring/reference.json`. Do not modify `eval/` to call a specific method or to
regenerate method outputs during evaluation.

## Resource Scale

Keep the activation dimension, concept set, train/validation/test split sizes,
prompt-level aggregation protocol, image prompt grid, local CLIP evaluator, and
evaluation classifier prototypes fixed. Improvements should come from better
concept localization and steering, not from making the benchmark larger,
simpler, or more separable.

## Compliance Checklist

- [ ] Uses the default `data/diffusion_activations.py` benchmark settings
- [ ] Uses the default `method/diffusion_generate.py` image prompt grid
- [ ] Does not train on validation or test samples
- [ ] Writes method artifacts compatible with `scripts/evaluate.sh`
- [ ] Does not modify evaluation metrics to favor one implementation
- [ ] Does not use external labeled data or larger substitute datasets
