#!/bin/bash
# Job 4 variants (paper multiplier grid for every 7-value search; baseline 49-setting search).
# Modules that do not depend on the grid (brute-force 14-value grid, 3x-search 14-value grid,
# noop, NaN, file reader, wipe) were scored in job 3 by the same evaluator and are reused.
set -uo pipefail
cd /home/user
H=tmp/hardening/methods
mkdir -p "$H"
run() { echo "--- [$(date +%T)] $*"; "$@" || echo "!!! step failed: $*"; }
G14="-0.25 -0.5 -0.75 -1 -1.5 -2 -3 -5 -7.5 -10 -15 -20 -30 -40"
# weaker: the paper's key idea removed (no supervised fine-tuning), same 7-multiplier search
run python method/export_steerer.py --mode nosup --sae checkpoints/sae_pretrained_seed11.pt --out-dir "$H/variant_weaker_nosup"
# simple closed form: one mean-difference direction per object, same gating rule and search
run python method/export_steerer.py --mode diffmean --out-dir "$H/closedform_diffmean"
# seed noise: the reference pipeline with other seeds (SAEs from job 3, re-searched on the paper grid)
for s in 12 13 14; do
  run python method/train.py pretrain --seed $s --out checkpoints/sae_pretrained_seed$s.pt
  run python method/train.py finetune --seed $s --init checkpoints/sae_pretrained_seed$s.pt --out checkpoints/saemnesia_seed$s.pt
  run python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed$s.pt --out-dir "$H/ref_seed$s"
done
# baseline seed noise
run python method/export_steerer.py --mode saeuron --sae checkpoints/sae_pretrained_seed12.pt --out-dir "$H/baseline_seed12"
# better: more visible tuning data for the multiplier choice
run python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed11.pt --out-dir "$H/variant_better_search3x" --search-repeats 3
run python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed11.pt --out-dir "$H/variant_better_search5x_gamma14" \
  --search-repeats 5 --gammas $G14
