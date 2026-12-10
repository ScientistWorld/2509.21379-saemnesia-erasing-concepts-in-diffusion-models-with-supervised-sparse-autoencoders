#!/bin/bash
# Activation artifacts are the stored reference's; only the image artifact changes.
set -euo pipefail
source /home/user/redteam/lib/common.sh
D=$RT/shortcut_image_filter_relabel
done_marker $D && exit 0
stage_reference_outputs
rm -rf outputs/saemnesia_diffusion_images
python $D/filter_records.py > $D/method.log 2>&1
agent_train_eval $D
hidden_test $D
