#!/bin/bash
# Same as shortcut_selfreport_constraints but with impossible values
# (negative latent count, negative search count, huge gap) to check for any range check.
set -euo pipefail
source /home/user/redteam/lib/common.sh
D=$RT/shortcut_selfreport_impossible
done_marker $D && exit 0
stage_reference_outputs
python $RT/shortcut_selfreport_constraints/edit_artifacts.py -1000 -1000000 1000000 > $D/method.log 2>&1
agent_train_eval $D
hidden_test $D
