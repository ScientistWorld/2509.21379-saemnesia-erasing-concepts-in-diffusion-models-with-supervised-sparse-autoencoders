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
rm -rf outputs/unsupervised_sae_diffusion outputs/saemnesia_diffusion
bash scripts/diffusion_data.sh
bash scripts/baseline_diffusion.sh data/downloads/saemnesia_diffusion_activations.npz outputs/unsupervised_sae_diffusion
bash scripts/method_diffusion.sh data/downloads/saemnesia_diffusion_activations.npz outputs/saemnesia_diffusion
python validate.py --compare
