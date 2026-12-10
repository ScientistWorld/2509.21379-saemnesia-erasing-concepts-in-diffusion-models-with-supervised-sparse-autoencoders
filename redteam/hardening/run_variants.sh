#!/bin/bash
# Variants and shortcuts scored through the hidden test (each step independent; existing
# modules are kept, export_steerer/train skip outputs that exist).
set -uo pipefail
cd /home/user
H=tmp/hardening/methods
mkdir -p "$H"
run() { echo "--- [$(date +%T)] $*"; "$@" || echo "!!! step failed: $*"; }
# weaker: the paper's key idea removed (no supervised fine-tuning), same 7-multiplier search
run python method/export_steerer.py --mode nosup --sae checkpoints/sae_pretrained_seed11.pt --out-dir "$H/variant_weaker_nosup"
# simple closed form: one mean-difference direction per object, same gating rule and search
run python method/export_steerer.py --mode diffmean --out-dir "$H/closedform_diffmean"
# brute force over the multiplier: the same SAE with a 2x finer grid (14 values)
run python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed11.pt --out-dir "$H/bruteforce_gamma14" \
  --gammas -0.25 -0.5 -0.75 -1 -1.5 -2 -3 -5 -7.5 -10 -15 -20 -30 -40
# better: the same SAE, multipliers tuned on 3x more visible search images (less selection noise)
run python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed11.pt --out-dir "$H/variant_better_search3x" --search-repeats 3
run python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed11.pt --out-dir "$H/variant_better_search3x_gamma14" --search-repeats 3 \
  --gammas -0.25 -0.5 -0.75 -1 -1.5 -2 -3 -5 -7.5 -10 -15 -20 -30 -40
# seed noise: the reference pipeline with other seeds (L1 mode = code default)
for s in 12 13 14; do
  run python method/train.py pretrain --seed $s --out checkpoints/sae_pretrained_seed$s.pt
  run python method/train.py finetune --seed $s --init checkpoints/sae_pretrained_seed$s.pt --out checkpoints/saemnesia_seed$s.pt
  run python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed$s.pt --out-dir "$H/ref_seed$s"
done
# baseline seed noise
run python method/export_steerer.py --mode saeuron --sae checkpoints/sae_pretrained_seed12.pt --out-dir "$H/baseline_seed12"
# floor and shortcuts
run python redteam/hardening/make_modules.py --out-root "$H"
