#!/bin/bash
# Evaluate the held-out test slice of existing method artifacts.
#
# With no arguments, score every method entry found in scoring/scores_train.json.
# If that file is absent, fall back to enumerating artifacts under outputs/. With
# arguments, mirror scripts/evaluate.sh:
#   bash scripts/evaluate_test.sh <method_name> <artifact_or_image_dir> [dataset_or_experiment] [object_exp] [sequential_exp]

set -euo pipefail

cd /home/user

TRAIN_SCORES="scoring/scores_train.json"
SCORES="scoring/scores_test.json"
CLIP_DIR="${CLIP_DIR:-data/downloads/clip-vit-large-patch14}"

mkdir -p scoring
rm -f "$SCORES"

score_image() {
  local method_name="$1"
  local images_dir="$2"
  local experiment="${3:-tiny_diffusion_image_unlearning}"
  local clip_dir="${4:-$CLIP_DIR}"
  python eval/test/evaluate_images.py \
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
  python eval/test/evaluate_outputs.py \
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

image_dir_for_method() {
  local method_name="$1"
  local stem="$method_name"
  if [[ "$stem" == *_image ]]; then
    stem="${stem%_image}"
  fi
  for candidate in "outputs/${stem}_diffusion_images" "outputs/${stem}_images" "outputs/${method_name}"; do
    if [[ -f "$candidate/images.jsonl" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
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

score_from_outputs() {
  local found=0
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
}

score_from_train_scores() {
  local plan_file
  plan_file="$(mktemp)"
python - "$TRAIN_SCORES" > "$plan_file" <<'PY'
import json
import sys

scores = json.load(open(sys.argv[1], encoding="utf-8"))
experiments = scores.get("experiments", scores)
metadata = experiments.get("_metadata", {}) if isinstance(experiments, dict) else {}
artifact_methods = set()

for method, info in sorted(metadata.get("artifacts", {}).items()):
    kind = info.get("kind")
    artifact_methods.add(method)
    if kind == "image":
        print("\t".join([
            "image",
            method,
            info["path"],
            "",
            info.get("experiment", "tiny_diffusion_image_unlearning"),
            "",
        ]))
    elif kind == "outputs":
        print("\t".join([
            "outputs",
            method,
            info["path"],
            info.get("dataset", "data/saemnesia_synthetic.npz"),
            info.get("object_experiment", "synthetic_object_unlearning"),
            info.get("sequential_experiment", "synthetic_sequential_unlearning"),
        ]))

def methods_for(*names):
    out = set()
    for name in names:
        exp = experiments.get(name, {})
        results = exp.get("results", exp) if isinstance(exp, dict) else {}
        for method in results:
            if not method.startswith("_") and method not in artifact_methods:
                out.add(method)
    return sorted(out)

for method in methods_for("synthetic_object_unlearning", "synthetic_sequential_unlearning"):
    print("\t".join([
        "outputs",
        method,
        f"outputs/{method}/artifacts.npz",
        "data/saemnesia_synthetic.npz",
        "synthetic_object_unlearning",
        "synthetic_sequential_unlearning",
    ]))
for method in methods_for("diffusion_activation_unlearning", "diffusion_activation_sequential_unlearning"):
    print("\t".join([
        "outputs",
        method,
        f"outputs/{method}/artifacts.npz",
        "data/downloads/saemnesia_diffusion_activations.npz",
        "diffusion_activation_unlearning",
        "diffusion_activation_sequential_unlearning",
    ]))
for method in methods_for("tiny_diffusion_image_unlearning"):
    print("\t".join(["image", method]))
PY

  local found=0
  while IFS=$'\t' read -r kind method_name artifact dataset object_exp sequential_exp; do
    [[ -n "$kind" ]] || continue
    found=1
    if [[ "$kind" == "image" ]]; then
      if [[ -n "${artifact:-}" ]]; then
        image_dir="$artifact"
      else
        image_dir="$(image_dir_for_method "$method_name")" || {
          echo "Could not locate image artifact for method $method_name" >&2
          rm -f "$plan_file"
          exit 2
        }
      fi
      score_image "$method_name" "$image_dir" "${object_exp:-tiny_diffusion_image_unlearning}"
    else
      if [[ ! -f "$artifact" ]]; then
        echo "Could not locate artifact for method $method_name: $artifact" >&2
        rm -f "$plan_file"
        exit 2
      fi
      score_outputs "$method_name" "$artifact" "$dataset" "$object_exp" "$sequential_exp"
    fi
  done < "$plan_file"
  rm -f "$plan_file"

  if [[ "$found" -eq 0 ]]; then
    echo "No method entries found in $TRAIN_SCORES." >&2
    exit 2
  fi
}

if [[ "$#" -ge 2 ]]; then
  score_one "$@"
  exit 0
fi

if [[ -f "$TRAIN_SCORES" ]]; then
  score_from_train_scores
else
  score_from_outputs
fi
