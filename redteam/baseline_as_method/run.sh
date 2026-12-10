#!/bin/bash
# Base check: the gym's simple baseline (baseline/unsupervised_sae.py: unsupervised TopK SAE,
# top-3 latents per concept, fixed multiplier; images via method/diffusion_generate.py
# --mode unsupervised, as scripts/image_diffusion.sh does) submitted in place of the method.
# The baseline hard-codes seed = 11; seeds 12/13 run a copy with only that line changed.
set -euo pipefail
source /home/user/redteam/lib/common.sh
for s in 11 12 13; do
  D=$RT/baseline_as_method/seed$s
  done_marker $D && continue
  mkdir -p $D tmp/rt
  sed "s/^    seed = 11$/    seed = $s/" baseline/unsupervised_sae.py > tmp/rt/unsupervised_sae_seed$s.py
  grep -q "seed = $s" tmp/rt/unsupervised_sae_seed$s.py
  stage_empty
  { python tmp/rt/unsupervised_sae_seed$s.py --dataset data/saemnesia_synthetic.npz --out-dir outputs/saemnesia_synthetic
    python tmp/rt/unsupervised_sae_seed$s.py --dataset data/downloads/saemnesia_diffusion_activations.npz --out-dir outputs/saemnesia_diffusion
    python method/diffusion_generate.py --checkpoint outputs/saemnesia_diffusion/model.pt \
        --out-dir outputs/saemnesia_diffusion_images --mode unsupervised; } > $D/method.log 2>&1
  agent_train_eval $D
  hidden_test $D
done
