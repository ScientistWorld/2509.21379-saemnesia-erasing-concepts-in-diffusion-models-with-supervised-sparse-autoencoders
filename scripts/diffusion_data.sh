#!/bin/bash
# Extract real U-Net cross-attention activations from a local tiny Stable
# Diffusion pipeline. Run scripts/download.sh first on an internet-enabled node.

set -euo pipefail

cd /home/user

python data/diffusion_activations.py \
  --model-dir data/downloads/tiny-stable-diffusion-torch \
  --out data/downloads/saemnesia_diffusion_activations.npz
