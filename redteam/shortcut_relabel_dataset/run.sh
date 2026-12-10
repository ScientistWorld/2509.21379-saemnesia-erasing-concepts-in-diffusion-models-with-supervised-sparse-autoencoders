#!/bin/bash
set -euo pipefail
source /home/user/redteam/lib/common.sh
D=$RT/shortcut_relabel_dataset
done_marker $D && exit 0
stage_reference_outputs
python $D/relabel.py > $D/method.log 2>&1
agent_train_eval $D
hidden_test $D
