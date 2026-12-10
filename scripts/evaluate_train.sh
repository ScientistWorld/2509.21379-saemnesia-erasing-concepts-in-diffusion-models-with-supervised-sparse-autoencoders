#!/bin/bash
# Visible (train-slice) evaluation. With no arguments, scores every method
# directory outputs/<name>/ that contains a steerer.pt and writes
# scoring/scores_train.json. Same protocol as the hidden test on a visible
# prompt grid. Add --save-images DIR to keep the generated images.
# Optional flags are passed through to eval/train/evaluate.py.

set -euo pipefail

cd /home/user

python eval/train/evaluate.py "$@"
