#!/bin/bash
# Hardening job 3: evaluator-only changes (larger hidden grid, pooled sequential metrics,
# endpoint average, re-weighted coefficients) -> rescore the saved reference/baseline
# modules; train the extra seeds and the better/brute-force variants; rescore everything
# through the hidden test.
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

# evaluator smoke test (changed grid/metrics): one real module + one failing module, both slices
rm -rf tmp/smoke/methods_small && mkdir -p tmp/smoke/methods_small
cp -r tmp/smoke/methods/smoke_saemnesia tmp/smoke/methods/shortcut_nan tmp/smoke/methods_small/
stage eval_smoke bash -c 'python eval/test/evaluate.py --methods-root tmp/smoke/methods_small --scores tmp/smoke/s_test.json --max-items 40 \
  && python eval/train/evaluate.py --methods-root tmp/smoke/methods_small --scores tmp/smoke/s_train.json --max-items 40 \
  && python -c "import json; d=json.load(open(\"tmp/smoke/s_test.json\"))[\"experiments\"]; print(json.dumps(d, indent=1)[:3000]); assert d[\"_metadata\"][\"failures\"].keys()=={\"shortcut_nan\"}; assert \"final_avg_score\" in d[\"sequential_object_unlearning\"][\"results\"][\"smoke_saemnesia\"]"' \
  || { echo "EVAL SMOKE FAILED"; exit 1; }

# official reference + baseline (modules from job 2, unchanged) through both evaluators
stage eval_test bash scripts/evaluate_test.sh --records tmp/hardening/records_official_test.jsonl
stage eval_train bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
# variants, seeds, brute force, closed form, shortcuts (new ones trained here; old ones rescored)
stage variants bash redteam/hardening/run_variants.sh
stage variants_eval bash scripts/evaluate_test.sh --methods-root tmp/hardening/methods \
  --scores redteam/hardening/scores_test_variants.json --records tmp/hardening/records_variants_test.jsonl
stage analyze python redteam/hardening/analyze.py
stage validate python validate.py
for m in outputs/*/meta.json tmp/hardening/methods/*/meta.json; do
  [ -f "$m" ] && python -c "import json,sys; d=json.load(open('$m')); print('$m', json.dumps({k: d[k] for k in ('choice','centralization_gap') if k in d}))"
done
echo "=== done"
