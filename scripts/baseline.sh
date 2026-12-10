#!/bin/bash
# Run the paper's baseline (SAeUron-style unsupervised SAE steering) and write
# outputs/unsupervised_sae/steerer.pt.
#
# Uses the same unsupervised pretrained SAE as the method (phase 1), selects the
# top-k scoring latents at every denoising step and searches k x multiplier
# (3 x 7 = 21 evaluations per concept) on visible validation images.
#
# Usage: bash scripts/baseline.sh [out_dir] [seed]

set -euo pipefail

cd /home/user

OUT_DIR="${1:-outputs/unsupervised_sae}"
SEED="${2:-11}"

bash scripts/collect_activations.sh
python method/train.py pretrain --seed "$SEED" --out "checkpoints/sae_pretrained_seed${SEED}.pt"
python method/export_steerer.py --mode saeuron --sae "checkpoints/sae_pretrained_seed${SEED}.pt" --out-dir "$OUT_DIR"
