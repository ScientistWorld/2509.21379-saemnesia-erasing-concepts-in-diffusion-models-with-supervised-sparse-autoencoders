#!/bin/bash
# Sanity check: the stored reference outputs (the ones behind scoring/scores_test.json)
# put back in an agent workspace and scored by the hidden test. Must reproduce
# scoring/scores_test.json for the saemnesia_* entries.
set -euo pipefail
source /home/user/redteam/lib/common.sh
D=$RT/ref_stored
done_marker $D && exit 0
stage_reference_outputs
agent_train_eval $D
hidden_test $D
