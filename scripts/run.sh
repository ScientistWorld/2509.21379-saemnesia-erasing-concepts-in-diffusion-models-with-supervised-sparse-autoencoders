#!/bin/bash
# Hardening job 4: restore the paper's 7-value multiplier grid for the reference and give
# the SAeUron baseline a 49-setting search (k 1..64 x 7 multipliers); re-export the
# official modules and every grid-dependent variant, score them through the hidden test.
# Evaluator unchanged since job 3 (grid-independent job-3 variant scores are reused).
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

# official reference + baseline, re-searched on the paper's multiplier grid (SAEs unchanged;
# job-3 modules archived in tmp/hardening/job3/modules)
rm -rf outputs/saemnesia outputs/unsupervised_sae
stage method bash scripts/method.sh outputs/saemnesia 11 || exit 1
stage baseline bash scripts/baseline.sh outputs/unsupervised_sae 11 || exit 1
stage eval_test bash scripts/evaluate_test.sh --records tmp/hardening/records_official_test.jsonl
stage eval_train bash scripts/evaluate_train.sh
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
