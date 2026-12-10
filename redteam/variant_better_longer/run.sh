#!/bin/bash
# Better variant: the reference method with 3x the training (pretrain and
# supervised fine-tune epochs both tripled). Three seeds.
set -euo pipefail
source /home/user/redteam/lib/common.sh
for s in 11 12 13; do
  bash $RT/lib/run_method.sh $RT/variant_better_longer/seed$s $s \
    "--pretrain-epochs 48 --finetune-epochs 66 --n-latents 80 --k 8" \
    "--pretrain-epochs 54 --finetune-epochs 108 --n-latents 96 --k 8"
done
