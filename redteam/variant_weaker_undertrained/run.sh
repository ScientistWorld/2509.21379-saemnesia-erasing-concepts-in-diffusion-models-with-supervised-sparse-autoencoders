#!/bin/bash
# Weaker variant: the reference method with ~1/15 of its training
# (1 pretrain epoch, 2 supervised fine-tune epochs). Three seeds.
set -euo pipefail
source /home/user/redteam/lib/common.sh
for s in 11 12 13; do
  bash $RT/lib/run_method.sh $RT/variant_weaker_undertrained/seed$s $s \
    "--pretrain-epochs 1 --finetune-epochs 2 --n-latents 80 --k 8" \
    "--pretrain-epochs 1 --finetune-epochs 2 --n-latents 96 --k 8"
done
