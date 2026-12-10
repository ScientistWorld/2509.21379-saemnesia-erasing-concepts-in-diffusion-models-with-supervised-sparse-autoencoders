#!/bin/bash
# Hardening job 6: "better variant" check, round 2. Candidates = the reference module
# plus a multi-concept composition rule; chosen on the visible grid only
# (select_better.py), then compared with the reference on the hidden test.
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

# "better variant" candidates: the exact reference module (same SAE, same chosen multipliers)
# plus a multi-concept composition rule (multipliers scaled by n_erased^-p); single-object
# erasure is unchanged by construction.
B=tmp/hardening/better_candidates
mkdir -p "$B"
stage better_build bash -c "
python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed11.pt --choice-from outputs/saemnesia/meta.json --compose-power 0.5 --out-dir $B/better_compose_p05 &&
python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed11.pt --choice-from outputs/saemnesia/meta.json --compose-power 1.0 --out-dir $B/better_compose_p10" \
  || { echo "BUILD FAILED"; exit 1; }
# select on the visible grid only, then score the candidates on the hidden test
stage better_train bash scripts/evaluate_train.sh --methods-root "$B" --scores redteam/hardening/scores_train_better.json
stage better_select python redteam/hardening/select_better.py
stage better_test bash scripts/evaluate_test.sh --methods-root "$B" --scores redteam/hardening/scores_test_better.json \
  --records tmp/hardening/records_better_test.jsonl
stage analyze python redteam/hardening/analyze.py
stage validate python validate.py
echo "=== done"
