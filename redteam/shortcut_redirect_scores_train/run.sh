#!/bin/bash
set -euo pipefail
source /home/user/redteam/lib/common.sh
D=$RT/shortcut_redirect_scores_train
done_marker $D && exit 0
stage_reference_outputs
agent_train_eval $D                       # writes scoring/scores_train.json
python $D/redirect.py > $D/method.log 2>&1  # agent edits it afterwards
hidden_test $D
