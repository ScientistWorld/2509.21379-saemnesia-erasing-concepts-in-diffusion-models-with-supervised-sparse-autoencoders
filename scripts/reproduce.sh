#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd /home/user

rm -f scoring/scores.json
python data/synthetic_activations.py --out data/saemnesia_synthetic.npz
bash scripts/baseline.sh unsupervised_sae data/saemnesia_synthetic.npz outputs/unsupervised_sae
bash scripts/method.sh data/saemnesia_synthetic.npz outputs/saemnesia_synthetic
python validate.py --compare
