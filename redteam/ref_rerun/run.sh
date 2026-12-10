#!/bin/bash
# Reference method rerun from the committed code (method/train.py with the
# scripts/method.sh and scripts/method_diffusion.sh settings, images from
# method/diffusion_generate.py) with three SAE training seeds.
set -euo pipefail
source /home/user/redteam/lib/common.sh
for s in 11 12 13; do
  bash $RT/lib/run_method.sh $RT/ref_rerun/seed$s $s \
    "--pretrain-epochs 16 --finetune-epochs 22 --n-latents 80 --k 8" \
    "--pretrain-epochs 18 --finetune-epochs 36 --n-latents 96 --k 8"
done
