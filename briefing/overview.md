# Overview

SAEMNESIA erases concepts from a text-to-image diffusion model at inference
time.

- It trains a sparse autoencoder on activations of one U-Net block.
- Supervised losses then tie each object and style concept to a single
  dedicated latent.
- Erasing a concept means steering that one latent instead of searching over
  many distributed latents.

The paper's claim: compared with an unsupervised SAE baseline (SAeUron), this
gives better unlearning and retention, much lower hyperparameter-search cost,
and a large gain in sequential multi-concept erasure.

This gym runs the full pipeline on Stable Diffusion v1.5.
- Concepts: 12 objects and 4 styles.
- Each method submits a TorchScript steering module.
- The evaluator plugs that module into the generator, renders hidden prompt
  grids, and judges the images with CLIP.

Scores cover:
- unlearning;
- retention of the other objects and of the styles;
- image fidelity to the unmodified model;
- how low-dimensional the edit is;

in both single-object and sequential (9-object) erasure.

See `problem.md` for the problem statement, `evaluation.md` for the submission
contract and metrics, and `method.md` for the reference implementation.
