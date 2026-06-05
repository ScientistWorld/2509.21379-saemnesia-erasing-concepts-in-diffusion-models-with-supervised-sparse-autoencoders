#!/bin/bash
# Generate images with SAE steering applied inside the diffusion denoising path
# and evaluate them with a method-independent CLIP image classifier.

set -euo pipefail

cd /home/user

BASELINE_CKPT="${1:-outputs/unsupervised_sae_diffusion/model.pt}"
METHOD_CKPT="${2:-outputs/saemnesia_diffusion/model.pt}"
BASELINE_OUT="${3:-outputs/unsupervised_sae_diffusion_images}"
METHOD_OUT="${4:-outputs/saemnesia_diffusion_images}"

python method/diffusion_generate.py \
  --checkpoint "$BASELINE_CKPT" \
  --out-dir "$BASELINE_OUT" \
  --mode unsupervised
bash scripts/evaluate.sh unsupervised_sae_image "$BASELINE_OUT" tiny_diffusion_image_unlearning

python method/diffusion_generate.py \
  --checkpoint "$METHOD_CKPT" \
  --out-dir "$METHOD_OUT" \
  --mode saemnesia
bash scripts/evaluate.sh saemnesia_image "$METHOD_OUT" tiny_diffusion_image_unlearning
