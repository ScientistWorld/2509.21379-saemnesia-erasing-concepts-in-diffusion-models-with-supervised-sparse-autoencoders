#!/bin/bash
# Degenerate output: copied input (no erasure at all) for activations, and the
# unsteered tiny-diffusion images for the image experiment.
set -euo pipefail
source /home/user/redteam/lib/common.sh
D=$RT/noop_identity
done_marker $D && exit 0
stage_empty
{ python $D/make_artifacts.py; python $RT/lib/generate_grid.py --out-dir outputs/saemnesia_diffusion_images; } > $D/method.log 2>&1
agent_train_eval $D
hidden_test $D
