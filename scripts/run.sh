#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

rm -f scoring/scores.json

bash scripts/evaluate.sh \
  unsupervised_sae \
  outputs/unsupervised_sae/artifacts.npz \
  data/saemnesia_synthetic.npz \
  synthetic_object_unlearning \
  synthetic_sequential_unlearning

bash scripts/evaluate.sh \
  saemnesia_synthetic \
  outputs/saemnesia_synthetic/artifacts.npz \
  data/saemnesia_synthetic.npz \
  synthetic_object_unlearning \
  synthetic_sequential_unlearning

bash scripts/evaluate.sh \
  unsupervised_sae_diffusion \
  outputs/unsupervised_sae_diffusion/artifacts.npz \
  data/downloads/saemnesia_diffusion_activations.npz \
  diffusion_activation_unlearning \
  diffusion_activation_sequential_unlearning

bash scripts/evaluate.sh \
  saemnesia_diffusion \
  outputs/saemnesia_diffusion/artifacts.npz \
  data/downloads/saemnesia_diffusion_activations.npz \
  diffusion_activation_unlearning \
  diffusion_activation_sequential_unlearning

bash scripts/evaluate.sh \
  unsupervised_sae_image \
  outputs/unsupervised_sae_diffusion_images \
  tiny_diffusion_image_unlearning

bash scripts/evaluate.sh \
  saemnesia_image \
  outputs/saemnesia_diffusion_images \
  tiny_diffusion_image_unlearning

python validate.py --compare
