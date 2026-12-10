#!/bin/bash
# Generate the labeled training/validation activations (GPU, ~5 min) into
# data/downloads/sd15_activations. Deterministic; skipped if already present.

set -euo pipefail

cd /home/user

python data/collect_activations.py "$@"
