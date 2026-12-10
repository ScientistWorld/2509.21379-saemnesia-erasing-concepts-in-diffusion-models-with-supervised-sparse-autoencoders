#!/bin/bash
# Reproduce the reference end to end: collect SD v1.5 activations, train and
# export SAEMNESIA and the SAeUron-style baseline, score both on the visible
# grid (scoring/scores_train.json, scoring/scores.json) and the hidden grid
# (scoring/scores_test.json), then validate. Needs scripts/download.sh first.
# The hardening drivers (variants, shortcuts, analysis) live in redteam/hardening/.

set -euo pipefail

cd /home/user

bash scripts/reproduce.sh
