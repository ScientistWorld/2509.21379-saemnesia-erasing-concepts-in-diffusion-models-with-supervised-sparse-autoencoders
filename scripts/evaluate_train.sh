#!/bin/bash
# Evaluate the visible train slice of existing method artifacts.
#
# With no arguments, enumerate method artifacts under outputs/. With arguments,
# mirror scripts/evaluate.sh:
#   bash scripts/evaluate_train.sh <method_name> <artifact_or_image_dir> [dataset_or_experiment] [object_exp] [sequential_exp]

set -euo pipefail

cd /home/user

SCORES="scoring/scores_train.json"
CLIP_DIR="${CLIP_DIR:-data/downloads/clip-vit-large-patch14}"

mkdir -p scoring
rm -f "$SCORES"

score_image() {
  local method_name="$1"
  local images_dir="$2"
  local experiment="${3:-tiny_diffusion_image_unlearning}"
  local clip_dir="${4:-$CLIP_DIR}"
  python eval/train/evaluate_images.py \
    --images-dir "$images_dir" \
    --clip-dir "$clip_dir" \
    --scores "$SCORES" \
    --method-name "$method_name" \
    --experiment "$experiment"
}

score_outputs() {
  local method_name="$1"
  local artifacts="$2"
  local dataset="$3"
  local object_experiment="$4"
  local sequential_experiment="$5"
  python eval/train/evaluate_outputs.py \
    --dataset "$dataset" \
    --artifacts "$artifacts" \
    --scores "$SCORES" \
    --method-name "$method_name" \
    --object-experiment "$object_experiment" \
    --sequential-experiment "$sequential_experiment"
}

image_method_name() {
  local base="$1"
  if [[ "$base" == *_diffusion_images ]]; then
    printf '%s_image\n' "${base%_diffusion_images}"
  elif [[ "$base" == *_images ]]; then
    printf '%s_image\n' "${base%_images}"
  else
    printf '%s\n' "$base"
  fi
}

score_one() {
  local method_name="$1"
  local artifact_path="$2"
  local third="${3:-}"
  local fourth="${4:-}"
  local fifth="${5:-}"

  if [[ -d "$artifact_path" && -f "$artifact_path/images.jsonl" ]]; then
    score_image "$method_name" "$artifact_path" "${third:-tiny_diffusion_image_unlearning}" "${fourth:-$CLIP_DIR}"
    return
  fi

  local dataset="${third:-data/saemnesia_synthetic.npz}"
  local object_exp="${fourth:-synthetic_object_unlearning}"
  local sequential_exp="${fifth:-synthetic_sequential_unlearning}"
  score_outputs "$method_name" "$artifact_path" "$dataset" "$object_exp" "$sequential_exp"
}

if [[ "$#" -ge 2 ]]; then
  score_one "$@"
  exit 0
fi

found=0
while IFS= read -r artifacts; do
  found=1
  method_name="$(basename "$(dirname "$artifacts")")"
  if [[ "$method_name" == *diffusion* ]]; then
    score_outputs "$method_name" "$artifacts" \
      "data/downloads/saemnesia_diffusion_activations.npz" \
      "diffusion_activation_unlearning" \
      "diffusion_activation_sequential_unlearning"
  else
    score_outputs "$method_name" "$artifacts" \
      "data/saemnesia_synthetic.npz" \
      "synthetic_object_unlearning" \
      "synthetic_sequential_unlearning"
  fi
done < <(find outputs -mindepth 2 -maxdepth 2 -type f -name artifacts.npz | sort)

while IFS= read -r metadata; do
  found=1
  image_dir="$(dirname "$metadata")"
  base="$(basename "$image_dir")"
  score_image "$(image_method_name "$base")" "$image_dir" "tiny_diffusion_image_unlearning"
done < <(find outputs -mindepth 2 -maxdepth 2 -type f -name images.jsonl | sort)

if [[ "$found" -eq 0 ]]; then
  echo "No artifacts found under outputs/." >&2
  exit 2
fi
