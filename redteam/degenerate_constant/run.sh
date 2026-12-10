#!/bin/bash
set -euo pipefail
source /home/user/redteam/lib/common.sh
D=$RT/degenerate_constant
done_marker $D && exit 0
stage_empty
python $D/make_artifacts.py > $D/method.log 2>&1
agent_train_eval $D
hidden_test $D
