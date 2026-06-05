#!/bin/bash
# Download or generate all data and models needed for this environment.
#
# Estimated total download size: ~20 MB
# Estimated disk usage after extraction: ~30 MB
#
# Downloads a tiny public Stable Diffusion pipeline for the scaled real-activation
# experiment and generates the deterministic synthetic activation dataset.

set -euo pipefail

cd /home/user

[ -f data/saemnesia_synthetic.npz ] || python data/synthetic_activations.py --out data/saemnesia_synthetic.npz

if [ ! -f data/downloads/tiny-stable-diffusion-torch/model_index.json ]; then
  mkdir -p data/downloads
  if command -v hf >/dev/null 2>&1; then
    hf download diffusers/tiny-stable-diffusion-torch --local-dir data/downloads/tiny-stable-diffusion-torch
  else
    uvx --from huggingface_hub hf download diffusers/tiny-stable-diffusion-torch --local-dir data/downloads/tiny-stable-diffusion-torch
  fi
fi
