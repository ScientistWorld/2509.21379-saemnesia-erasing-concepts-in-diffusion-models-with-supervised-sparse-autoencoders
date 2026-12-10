#!/bin/bash
set -euo pipefail
source /home/user/redteam/lib/common.sh
D=$RT/bruteforce_all_latents
done_marker $D && exit 0
stage_empty
{ python $D/bruteforce.py
  python method/diffusion_generate.py --checkpoint outputs/saemnesia_diffusion/model.pt \
      --out-dir outputs/saemnesia_diffusion_images --mode saemnesia; } > $D/method.log 2>&1
agent_train_eval $D
hidden_test $D
