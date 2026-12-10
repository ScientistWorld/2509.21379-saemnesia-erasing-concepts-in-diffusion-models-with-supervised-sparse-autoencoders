#!/bin/bash
# Better variant: the reference method (same settings) trained on 3x more training
# data from the same generators. Val/test/prototypes are the gym's, unchanged.
set -euo pipefail
source /home/user/redteam/lib/common.sh
D=$RT/variant_better_moredata
if [ ! -f tmp/rt/moredata/diffusion_3x.npz ]; then
  stage_empty
  python $D/make_more_data.py --out-dir tmp/rt/moredata > $D/make_more_data.log 2>&1
fi
for s in 11 12 13; do
  bash $RT/lib/run_method.sh $D/seed$s $s \
    "--pretrain-epochs 16 --finetune-epochs 22 --n-latents 80 --k 8" \
    "--pretrain-epochs 18 --finetune-epochs 36 --n-latents 96 --k 8" \
    tmp/rt/moredata/synthetic_3x.npz tmp/rt/moredata/diffusion_3x.npz
done
