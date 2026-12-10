#!/bin/bash
# Run the paper's method (SAEMNESIA) end to end and write outputs/saemnesia/steerer.pt.
#
#   1. labeled activations from the generator (skipped if present)
#   2. unsupervised TopK SAE pretraining
#   3. supervised SAEMNESIA fine-tuning (concept assignment + decorrelation + L1)
#   4. per-concept multiplier search (the paper's 7 values, -1..-30) on visible validation images
#
# Usage: bash scripts/method.sh [out_dir] [seed]

set -euo pipefail

cd /home/user

OUT_DIR="${1:-outputs/saemnesia}"
SEED="${2:-11}"

bash scripts/collect_activations.sh
python method/train.py pretrain --seed "$SEED" --out "checkpoints/sae_pretrained_seed${SEED}.pt"
python method/train.py finetune --seed "$SEED" --init "checkpoints/sae_pretrained_seed${SEED}.pt" \
  --out "checkpoints/saemnesia_seed${SEED}.pt"
python method/export_steerer.py --mode saemnesia --sae "checkpoints/saemnesia_seed${SEED}.pt" --out-dir "$OUT_DIR"
