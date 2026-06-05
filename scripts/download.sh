#!/bin/bash
# Download or generate all data and models needed for this environment.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: <1 MB
#
# No external datasets or weights are required for the scaled reproduction.
# The activation dataset is generated locally and deterministically from code.

set -euo pipefail

cd /home/user

[ -f data/saemnesia_synthetic.npz ] || python data/synthetic_activations.py --out data/saemnesia_synthetic.npz
