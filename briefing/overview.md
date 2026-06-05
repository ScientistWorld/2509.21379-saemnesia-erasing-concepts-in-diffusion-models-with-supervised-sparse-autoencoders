# Overview

SAEMNESIA addresses concept erasure in diffusion models by training supervised
sparse autoencoders whose latents align one-to-one with labeled concepts. This
centralization lets the method remove a concept by steering a single latent
rather than searching over many latent combinations.

This reproduction implements the paper's TopK SAE, supervised
concept-assignment/decorrelation losses, score-based concept mapping, and
single-latent steering on a scaled real-diffusion activation benchmark. The
environment compares the supervised method against an unsupervised SAE baseline
and scores both unlearning effectiveness and retention/search constraints.
