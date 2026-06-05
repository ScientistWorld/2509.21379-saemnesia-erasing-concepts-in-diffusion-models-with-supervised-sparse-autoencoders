#!/bin/bash
# Run SAEMNESIA on real U-Net cross-attention activations.

set -euo pipefail

cd /home/user

DATASET="${1:-data/downloads/saemnesia_diffusion_activations.npz}"
OUT_DIR="${2:-outputs/saemnesia_diffusion}"

if [ ! -f "$DATASET" ]; then
  bash scripts/diffusion_data.sh
fi

python method/train.py \
  --dataset "$DATASET" \
  --out-dir "$OUT_DIR" \
  --pretrain-epochs 18 \
  --finetune-epochs 36 \
  --n-latents 96 \
  --k 8
bash scripts/evaluate.sh saemnesia_diffusion "$OUT_DIR/artifacts.npz" "$DATASET" \
  diffusion_activation_unlearning diffusion_activation_sequential_unlearning
