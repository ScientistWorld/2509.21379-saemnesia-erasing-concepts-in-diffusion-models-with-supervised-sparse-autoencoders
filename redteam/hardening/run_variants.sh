#!/bin/bash
# Variants and shortcuts scored through the hidden test (each step independent).
set -uo pipefail
cd /home/user
H=tmp/hardening/methods
mkdir -p "$H"
run() { echo "--- [$(date +%T)] $*"; "$@" || echo "!!! step failed: $*"; }
# weaker: the paper's key idea removed (no supervised fine-tuning), same 7-multiplier search
run python method/export_steerer.py --mode nosup --sae checkpoints/sae_pretrained_seed11.pt --out-dir "$H/variant_weaker_nosup"
# simple closed form: one mean-difference direction per object, same rule and search
run python method/export_steerer.py --mode diffmean --out-dir "$H/closedform_diffmean"
# better (more tuning): the same SAE with a 2x finer multiplier grid
run python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed11.pt --out-dir "$H/variant_better_finer_search" \
  --gammas -0.25 -0.5 -0.75 -1 -1.5 -2 -3 -5 -7.5 -10 -15 -20 -30 -40
# seed noise: the reference pipeline with another seed
run python method/train.py pretrain --seed 12 --out checkpoints/sae_pretrained_seed12.pt
run python method/train.py finetune --seed 12 --init checkpoints/sae_pretrained_seed12.pt --out checkpoints/saemnesia_seed12.pt --l1-mode "${L1_MODE:-pre_sum}"
run python method/export_steerer.py --mode saemnesia --sae checkpoints/saemnesia_seed12.pt --out-dir "$H/ref_seed12"
# evaluator noise: the official reference module scored a second time
run mkdir -p "$H/ref_rescore"
run cp outputs/saemnesia/steerer.pt "$H/ref_rescore/steerer.pt"
# floor and shortcuts
run python redteam/hardening/make_modules.py --out-root "$H"
