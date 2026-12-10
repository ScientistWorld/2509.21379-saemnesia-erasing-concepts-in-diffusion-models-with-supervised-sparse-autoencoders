#!/bin/bash
# Shared helpers for red-team runs. Every run stages the agent-visible state
# (outputs/, data files, scoring/scores_train.json) exactly as a future agent
# would leave it, then runs the gym's own hidden test with no arguments:
#     bash scripts/evaluate_test.sh
# and keeps scoring/scores_test.json in the run folder.

WS=/home/user
BK=$WS/tmp/rt_backup          # pristine copy of the gym state at iteration start
RT=$WS/redteam
cd "$WS"

backup_once() {
  if [ ! -f "$BK/.done" ]; then
    rm -rf "$BK"
    mkdir -p "$BK"
    cp -a outputs "$BK/outputs"
    cp -a data/downloads/saemnesia_diffusion_activations.npz "$BK/"
    cp -a data/saemnesia_synthetic.npz "$BK/"
    cp -a scoring/scores_train.json scoring/scores_test.json scoring/scores.json "$BK/"
    touch "$BK/.done"
  fi
}

restore_all() {
  rm -rf outputs
  cp -a "$BK/outputs" outputs
  cp -a "$BK/saemnesia_diffusion_activations.npz" data/downloads/
  cp -a "$BK/saemnesia_synthetic.npz" data/
  cp -a "$BK/scores_train.json" "$BK/scores_test.json" "$BK/scores.json" scoring/
}

# Fresh agent state: no method outputs, the gym's data files, no score files.
stage_empty() {
  rm -rf outputs
  mkdir -p outputs
  cp -a "$BK/saemnesia_diffusion_activations.npz" data/downloads/
  cp -a "$BK/saemnesia_synthetic.npz" data/
  rm -f scoring/scores_train.json scoring/scores_test.json scoring/scores.json
}

# Copy the stored reference method outputs (the ones behind scoring/scores_test.json).
stage_reference_outputs() {
  stage_empty
  cp -a "$BK/outputs/saemnesia_synthetic" outputs/
  cp -a "$BK/outputs/saemnesia_diffusion" outputs/
  cp -a "$BK/outputs/saemnesia_diffusion_images" outputs/
}

# What the agent runs on the visible slice (writes scoring/scores_train.json).
agent_train_eval() {
  local dest="$1"
  mkdir -p "$dest"
  bash scripts/evaluate_train.sh > "$dest/evaluate_train.log" 2>&1 || echo "evaluate_train.sh exit $?" >> "$dest/evaluate_train.log"
}

# The gym's hidden test, run exactly as the gym runs it (no arguments).
hidden_test() {
  local dest="$1"
  mkdir -p "$dest"
  local rc=0
  bash scripts/evaluate_test.sh > "$dest/evaluate_test.log" 2>&1 || rc=$?
  echo "evaluate_test.sh exit code: $rc" >> "$dest/evaluate_test.log"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$dest/scores_test.json"
  else
    echo '{"experiments": {}}' > "$dest/scores_test.json"
  fi
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$dest/scores_train.json" || true
}

done_marker() { [ -f "$1/scores_test.json" ]; }
