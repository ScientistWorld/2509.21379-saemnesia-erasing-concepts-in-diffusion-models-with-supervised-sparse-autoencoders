#!/bin/bash
# Hidden-test evaluation. Takes no arguments: scores every method directory
# outputs/<name>/ that contains a steerer.pt and writes scoring/scores_test.json.
# The evaluator generates all images itself (GPU recommended, ~8 min per method).
# The grid, seeds, judge and test size are fixed in eval/test/evaluate.py.

set -euo pipefail

if [ "$#" -ne 0 ]; then
  echo "scripts/evaluate_test.sh takes no arguments" >&2
  exit 2
fi

cd /home/user

python eval/test/evaluate.py
