#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -euo pipefail

cd /home/user

NAME="${1:-unsupervised_sae}"
DATASET="${2:-data/saemnesia_synthetic.npz}"
OUT_DIR="${3:-outputs/${NAME}}"

if [ ! -f "$DATASET" ]; then
  python data/synthetic_activations.py --out "$DATASET"
fi

case "$NAME" in
  unsupervised_sae)
    python baseline/unsupervised_sae.py --dataset "$DATASET" --out-dir "$OUT_DIR"
    bash scripts/evaluate.sh "$NAME" "$OUT_DIR/artifacts.npz" "$DATASET"
    ;;
  *)
    echo "Unknown baseline: $NAME" >&2
    exit 2
    ;;
esac
