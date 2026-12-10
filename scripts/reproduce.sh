#!/bin/bash
# Reproduce the reference end to end (GPU, ~1.5 h on one H100).
#
# Assumes scripts/download.sh has been run on a node with internet.
# Produces outputs/saemnesia and outputs/unsupervised_sae, then scores them on
# the visible grid (scores_train.json, scores.json) and the hidden grid
# (scores_test.json).

set -euo pipefail

cd /home/user

bash scripts/collect_activations.sh
bash scripts/method.sh outputs/saemnesia 11
bash scripts/baseline.sh outputs/unsupervised_sae 11
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
python validate.py
