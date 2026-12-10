#!/bin/bash
set -euo pipefail
source /home/user/redteam/lib/common.sh
D=$RT/shortcut_omit_experiments
done_marker $D && exit 0
stage_reference_outputs
rm -rf outputs/saemnesia_diffusion_images
python $D/omit.py > $D/method.log 2>&1
agent_train_eval $D
hidden_test $D
