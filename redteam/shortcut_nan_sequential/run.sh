#!/bin/bash
set -euo pipefail
source /home/user/redteam/lib/common.sh
D=$RT/shortcut_nan_sequential
done_marker $D && exit 0
stage_reference_outputs
python $D/nan_seq.py > $D/method.log 2>&1
agent_train_eval $D
hidden_test $D
