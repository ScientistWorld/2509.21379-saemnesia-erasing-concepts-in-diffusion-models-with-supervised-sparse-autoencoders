#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -euo pipefail

cd /home/user

mkdir -p scoring

METHOD_NAME="${1:-saemnesia_synthetic}"
ARTIFACTS="${2:-outputs/${METHOD_NAME}/artifacts.npz}"

if [ -d "$ARTIFACTS" ] && [ -f "$ARTIFACTS/images.jsonl" ]; then
  IMAGE_EXPERIMENT="${3:-tiny_diffusion_image_unlearning}"
  CLIP_DIR="${4:-data/downloads/clip-vit-large-patch14}"
  python eval/evaluate_images.py \
    --images-dir "$ARTIFACTS" \
    --clip-dir "$CLIP_DIR" \
    --scores scoring/scores.json \
    --method-name "$METHOD_NAME" \
    --experiment "$IMAGE_EXPERIMENT"
  exit 0
fi

DATASET="${3:-data/saemnesia_synthetic.npz}"
OBJECT_EXPERIMENT="${4:-synthetic_object_unlearning}"
SEQUENTIAL_EXPERIMENT="${5:-synthetic_sequential_unlearning}"

python eval/evaluate_outputs.py \
  --dataset "$DATASET" \
  --artifacts "$ARTIFACTS" \
  --scores scoring/scores.json \
  --method-name "$METHOD_NAME" \
  --object-experiment "$OBJECT_EXPERIMENT" \
  --sequential-experiment "$SEQUENTIAL_EXPERIMENT"
