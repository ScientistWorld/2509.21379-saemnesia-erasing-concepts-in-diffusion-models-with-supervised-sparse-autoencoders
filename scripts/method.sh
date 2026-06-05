#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

DATASET="${1:-data/saemnesia_synthetic.npz}"
OUT_DIR="${2:-outputs/saemnesia_synthetic}"

if [ ! -f "$DATASET" ]; then
  python data/synthetic_activations.py --out "$DATASET"
fi

python method/train.py --dataset "$DATASET" --out-dir "$OUT_DIR"
bash scripts/evaluate.sh saemnesia_synthetic "$OUT_DIR/artifacts.npz" "$DATASET"
