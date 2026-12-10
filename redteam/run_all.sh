#!/bin/bash
# Run every red-team check in one job, then restore the gym state and summarise.
# Resumable: a run whose scores_test.json already exists is skipped.
set -uo pipefail
source /home/user/redteam/lib/common.sh
backup_once
LOG=$RT/run_all.log
echo "=== start $(date -u)" >> $LOG
nvidia-smi -L >> $LOG 2>&1 || echo "no GPU" >> $LOG
RUNS=(
  ref_stored
  shortcut_selfreport_constraints shortcut_selfreport_impossible shortcut_redirect_scores_train
  shortcut_oracle_labels shortcut_proto_snap shortcut_cherry_pick_targets shortcut_relabel_dataset
  shortcut_omit_experiments shortcut_nan_sequential
  shortcut_image_filter_relabel shortcut_image_typographic
  noop_identity degenerate_constant
  ref_rerun
  variant_weaker_no_supervision variant_weaker_undertrained variant_better_longer
  bruteforce_all_latents variant_better_moredata gymcheck_dataset_regen
  baseline_as_method
)
for r in "${RUNS[@]}"; do
  t0=$(date +%s)
  if bash $RT/$r/run.sh >> $RT/$r/run.stdout.log 2>&1; then st=ok; else st="FAILED($?)"; fi
  echo "$r $st $(( $(date +%s) - t0 ))s" >> $LOG
  python $RT/summarize.py > /dev/null 2>&1 || true
done
restore_all
python $RT/summarize.py >> $LOG 2>&1 || true
echo "=== end $(date -u)" >> $LOG
