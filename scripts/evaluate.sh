#!/bin/bash
# Standard evaluation: the visible-grid evaluator, writing scoring/scores.json.
#
# Scores every method directory outputs/<name>/ that contains a steerer.pt
# (a TorchScript steering module; see briefing/evaluation.md). Uses only code in
# eval/ and the pinned public models fetched by scripts/download.sh.
#
#   bash scripts/evaluate.sh                         # every method under outputs/
#   bash scripts/evaluate.sh --methods-root DIR      # every method under DIR/
#   bash scripts/evaluate.sh --save-images tmp/imgs  # also keep the generated images

set -euo pipefail

cd /home/user

python eval/train/evaluate.py --scores scoring/scores.json "$@"
