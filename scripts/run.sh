#!/bin/bash
# Hardening job (2nd): L1-normalisation sweep for the reference (the first run used a
# per-latent mean that made the L1 term ~5120x too weak), reference + baseline through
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

# quick check of the changed training code on the tiny smoke activations
stage quickcheck bash -c 'for v in pre_sum topk_sum pre_abs_sum; do python method/train.py finetune --acts tmp/smoke/acts --init tmp/smoke/pre.pt --out tmp/smoke/ft_$v.pt --epochs 2 --l1-mode $v --force || exit 1; done' \
  || { echo "QUICKCHECK FAILED"; exit 1; }

# L1-normalisation sweep for the reference (visible search only), then install the pick
stage l1_sweep bash redteam/hardening/l1_sweep.sh
stage pick_l1 python redteam/hardening/pick_l1.py || exit 1
L1_MODE=$(tail -n 1 "$LOG/pick_l1.log")
echo "L1_MODE=$L1_MODE"
[ -f "checkpoints/diag/ft_${L1_MODE}.pt" ] || { echo "winner checkpoint missing"; exit 1; }
cp "checkpoints/diag/ft_${L1_MODE}.pt" checkpoints/saemnesia_seed11.pt
rm -rf outputs/saemnesia
cp -r "tmp/hardening/l1_sweep/${L1_MODE}" outputs/saemnesia
export L1_MODE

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
