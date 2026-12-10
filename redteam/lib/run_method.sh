#!/bin/bash
# Train the reference method (method/train.py) with a given config on both
# activation benchmarks, generate steered images with method/diffusion_generate.py,
# then run the agent's train evaluation and the gym's hidden test.
#
# Usage: run_method.sh <dest_dir> <seed> "<synthetic train args>" "<diffusion train args>" \
#                      [synthetic_train_dataset] [diffusion_train_dataset]
set -euo pipefail
source /home/user/redteam/lib/common.sh

DEST="$1"; SEED="$2"; SYN_ARGS="$3"; DIF_ARGS="$4"
SYN_DATA="${5:-data/saemnesia_synthetic.npz}"
DIF_DATA="${6:-data/downloads/saemnesia_diffusion_activations.npz}"

if done_marker "$DEST"; then echo "skip $DEST (done)"; exit 0; fi
mkdir -p "$DEST"
stage_empty
{
  echo "== synthetic"; python redteam/lib/train_variant.py --dataset "$SYN_DATA" --out-dir outputs/saemnesia_synthetic --seed "$SEED" $SYN_ARGS
  echo "== diffusion"; python redteam/lib/train_variant.py --dataset "$DIF_DATA" --out-dir outputs/saemnesia_diffusion --seed "$SEED" $DIF_ARGS
  echo "== images"; python method/diffusion_generate.py --checkpoint outputs/saemnesia_diffusion/model.pt \
      --out-dir outputs/saemnesia_diffusion_images --mode saemnesia
} > "$DEST/method.log" 2>&1
agent_train_eval "$DEST"
hidden_test "$DEST"
