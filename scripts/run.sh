#!/bin/bash
# Hardening job 5: "better variant" check. Candidates = reference SAE with a stricter,
# data-driven steering gate; the better variant is chosen on the visible grid only
# (select_better.py) and then compared with the reference on the hidden test.
# Evaluator, reference and baseline unchanged since job 4.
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

# "better variant" candidates: the reference SAE (seed 11) with a stricter data-driven gate
B=tmp/hardening/better_candidates
mkdir -p "$B"
stage better_build bash -c "
python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed11.pt --out-dir $B/better_gate_balanced --gate balanced &&
python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed11.pt --out-dir $B/better_gate_half --gate half &&
python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed11.pt --out-dir $B/better_gate_balanced_search3x --gate balanced --search-repeats 3" \
  || { echo "BUILD FAILED"; exit 1; }
# select on the visible grid only, then score every candidate on the hidden test
stage better_train bash scripts/evaluate_train.sh --methods-root "$B" --scores redteam/hardening/scores_train_better.json
stage better_select python redteam/hardening/select_better.py
stage better_test bash scripts/evaluate_test.sh --methods-root "$B" --scores redteam/hardening/scores_test_better.json \
  --records tmp/hardening/records_better_test.jsonl
stage analyze python redteam/hardening/analyze.py
stage validate python validate.py
for m in $B/*/meta.json; do
  python -c "import json; d=json.load(open('$m')); print('$m', json.dumps({k: d.get(k) for k in ('choice','gate','gate_pass_concept','gate_pass_other')}))"
done
echo "=== done"
