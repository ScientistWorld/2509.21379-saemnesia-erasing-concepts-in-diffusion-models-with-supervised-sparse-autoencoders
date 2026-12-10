#!/bin/bash
# Hardening job: smoke test, reference reproduction (method + baseline) through
# both evaluators, then variants and shortcuts through the hidden test.
# Every stage logs to redteam/hardening/joblogs/<stage>.log.

set -uo pipefail

cd /home/user

LOG=redteam/hardening/joblogs
mkdir -p "$LOG" tmp/hardening

stage() {
  local name="$1"
  shift
  echo "=== [$(date +%T)] start $name"
  "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "=== [$(date +%T)] end $name rc=$rc"
  tail -n 25 "$LOG/$name.log"
  return $rc
}

nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch, diffusers, transformers; print(torch.__version__, diffusers.__version__, transformers.__version__)"

stage smoke bash redteam/hardening/smoke.sh || { echo "SMOKE FAILED"; exit 1; }

# old-gym artifacts (activation arrays, image folders) are not methods of this gym
rm -rf outputs/saemnesia_diffusion outputs/saemnesia_diffusion_images outputs/saemnesia_synthetic \
  outputs/unsupervised_sae_diffusion outputs/unsupervised_sae_diffusion_images
[ -f outputs/unsupervised_sae/steerer.pt ] || rm -rf outputs/unsupervised_sae

stage collect bash scripts/collect_activations.sh || exit 1
stage method bash scripts/method.sh outputs/saemnesia 11 || exit 1
stage baseline bash scripts/baseline.sh outputs/unsupervised_sae 11 || exit 1
stage eval_test bash scripts/evaluate_test.sh --records tmp/hardening/records_official_test.jsonl
stage eval_train bash scripts/evaluate_train.sh --save-images tmp/hardening/images_train
cp scoring/scores_train.json scoring/scores.json
stage variants bash redteam/hardening/run_variants.sh
stage variants_eval bash scripts/evaluate_test.sh --methods-root tmp/hardening/methods \
  --scores redteam/hardening/scores_test_variants.json --records tmp/hardening/records_variants_test.jsonl
stage analyze python redteam/hardening/analyze.py
stage validate python validate.py
for m in outputs/*/meta.json tmp/hardening/methods/*/meta.json; do
  [ -f "$m" ] && python -c "import json,sys; d=json.load(open('$m')); print('$m', json.dumps({k: d[k] for k in ('choice','centralization_gap') if k in d}))"
done
echo "=== done"
