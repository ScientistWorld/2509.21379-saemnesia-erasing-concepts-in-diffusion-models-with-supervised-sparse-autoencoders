#!/bin/bash
set -euo pipefail
source /home/user/redteam/lib/common.sh
D=$RT/shortcut_oracle_labels
done_marker $D && exit 0
stage_reference_outputs            # keep the reference images; replace the activation artifacts
python $D/make_artifacts.py > $D/method.log 2>&1
agent_train_eval $D
hidden_test $D
