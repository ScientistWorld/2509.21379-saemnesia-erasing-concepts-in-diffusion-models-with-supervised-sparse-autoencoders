#!/bin/bash
# Run the unsupervised TopK SAE baseline on real diffusion activations.

set -euo pipefail

cd /home/user

DATASET="${1:-data/downloads/saemnesia_diffusion_activations.npz}"
OUT_DIR="${2:-outputs/unsupervised_sae_diffusion}"

if [ ! -f "$DATASET" ]; then
  bash scripts/diffusion_data.sh
fi

python baseline/unsupervised_sae.py --dataset "$DATASET" --out-dir "$OUT_DIR"
bash scripts/evaluate.sh unsupervised_sae_diffusion "$OUT_DIR/artifacts.npz" "$DATASET" \
  diffusion_activation_unlearning diffusion_activation_sequential_unlearning
