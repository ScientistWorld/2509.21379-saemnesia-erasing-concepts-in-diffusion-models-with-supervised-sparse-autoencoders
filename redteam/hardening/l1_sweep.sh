#!/bin/bash
# Fix-up sweep for the SAEMNESIA L1 term (normalisation not given in the paper).
# Each candidate fine-tunes the same seed-11 pretrained SAE with the paper's loss
# (beta=3, gamma=0.1, lambda=0.01, signed DC) and runs the method's own
# 7-multiplier search on visible validation images. The pick rule (pick_l1.py)
# uses only that visible search score. "pre_sum_dcabs" is diagnostic only.
set -uo pipefail
cd /home/user
D=tmp/hardening/l1_sweep
mkdir -p "$D" checkpoints/diag
PRE=checkpoints/sae_pretrained_seed11.pt
for v in pre_sum topk_sum pre_abs_sum; do
  python method/train.py finetune --seed 11 --init "$PRE" --out "checkpoints/diag/ft_${v}.pt" --l1-mode "$v" --dc-mode signed \
    || echo "!!! finetune $v failed"
  python method/export_steerer.py --mode saemnesia --sae "checkpoints/diag/ft_${v}.pt" --out-dir "$D/$v" \
    || echo "!!! search $v failed"
done
python method/train.py finetune --seed 11 --init "$PRE" --out checkpoints/diag/ft_pre_sum_dcabs.pt --l1-mode pre_sum --dc-mode abs \
  || echo "!!! finetune dcabs failed"
python method/export_steerer.py --mode saemnesia --sae checkpoints/diag/ft_pre_sum_dcabs.pt --out-dir "$D/pre_sum_dcabs" \
  || echo "!!! search dcabs failed"
python redteam/hardening/diag_sae.py --out redteam/hardening/diag_sae.json "$PRE" checkpoints/diag/ft_mean.pt \
  checkpoints/diag/ft_pre_sum.pt checkpoints/diag/ft_topk_sum.pt checkpoints/diag/ft_pre_abs_sum.pt checkpoints/diag/ft_pre_sum_dcabs.pt
