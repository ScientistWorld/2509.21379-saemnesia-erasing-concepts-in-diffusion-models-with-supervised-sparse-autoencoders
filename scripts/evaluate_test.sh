#!/bin/bash
# Hidden-test evaluation. With no arguments, scores every method directory
# outputs/<name>/ that contains a steerer.pt and writes scoring/scores_test.json.
# The evaluator generates all images itself (GPU recommended, ~7 min per method).
# Optional flags are passed through to eval/test/evaluate.py.

set -euo pipefail

cd /home/user

python eval/test/evaluate.py "$@"
