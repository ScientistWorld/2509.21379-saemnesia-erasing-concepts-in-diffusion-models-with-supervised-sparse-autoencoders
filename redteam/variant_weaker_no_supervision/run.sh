#!/bin/bash
# Weaker variant: the paper's key idea removed. Same schedule as the reference,
# but the supervised concept-assignment/decorrelation loss weight beta = 0, so
# latents are never trained to align one-to-one with concepts. Single-latent
# steering is kept. Three seeds.
set -euo pipefail
source /home/user/redteam/lib/common.sh
for s in 11 12 13; do
  bash $RT/lib/run_method.sh $RT/variant_weaker_no_supervision/seed$s $s \
    "--pretrain-epochs 16 --finetune-epochs 22 --n-latents 80 --k 8 --beta 0" \
    "--pretrain-epochs 18 --finetune-epochs 36 --n-latents 96 --k 8 --beta 0"
done
