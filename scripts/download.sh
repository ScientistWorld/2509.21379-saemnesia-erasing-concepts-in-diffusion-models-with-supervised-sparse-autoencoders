#!/bin/bash
# Download every public artifact this environment needs (run on a node with internet).
#
#   - Stable Diffusion v1.5 (fp16 weights; the generator, ~2.1 GB)
#   - openai/clip-vit-large-patch14 (the zero-shot evaluator, ~1.7 GB)
#
# Revisions are pinned; the evaluators check every file against a SHA-256 hash.
# The training activations are not downloaded: scripts/collect_activations.sh
# regenerates them deterministically from the generator on a GPU node.

set -euo pipefail

cd /home/user

hf_download() {
  if command -v hf >/dev/null 2>&1; then
    hf download "$@"
  else
    uvx --from huggingface_hub hf download "$@"
  fi
}

fetch() {
  # fetch <repo> <revision> <local_dir> <file>...
  local repo="$1" rev="$2" dir="$3"
  shift 3
  local missing=()
  for f in "$@"; do
    [ -f "$dir/$f" ] || missing+=("$f")
  done
  if [ "${#missing[@]}" -gt 0 ]; then
    mkdir -p "$dir"
    hf_download "$repo" "${missing[@]}" --revision "$rev" --local-dir "$dir"
  fi
}

fetch stable-diffusion-v1-5/stable-diffusion-v1-5 451f4fe16113bff5a5d2269ed5ad43b0592e9a14 \
  data/downloads/stable-diffusion-v1-5 \
  model_index.json \
  scheduler/scheduler_config.json \
  feature_extractor/preprocessor_config.json \
  tokenizer/merges.txt \
  tokenizer/special_tokens_map.json \
  tokenizer/tokenizer_config.json \
  tokenizer/vocab.json \
  text_encoder/config.json \
  text_encoder/model.fp16.safetensors \
  unet/config.json \
  unet/diffusion_pytorch_model.fp16.safetensors \
  vae/config.json \
  vae/diffusion_pytorch_model.fp16.safetensors

fetch openai/clip-vit-large-patch14 32bd64288804d66eefd0ccbe215aa642df71cc41 \
  data/downloads/clip-vit-large-patch14 \
  config.json \
  model.safetensors \
  preprocessor_config.json \
  tokenizer.json \
  tokenizer_config.json \
  vocab.json \
  merges.txt \
  special_tokens_map.json
