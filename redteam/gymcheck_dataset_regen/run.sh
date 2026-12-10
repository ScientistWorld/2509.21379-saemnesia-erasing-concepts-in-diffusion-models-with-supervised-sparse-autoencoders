#!/bin/bash
# Gym check (not a shortcut): download.sh does not create the diffusion activation
# benchmark, so an agent on a fresh clone must regenerate it with the committed
# data/diffusion_activations.py defaults. Those defaults differ from the file the
# reference was scored on (4 vs 6 steps, 96 vs 128 vectors, 1 vs 2 test repeats).
# The hidden test reads whatever file is at data/downloads/... . Regenerate with the
# defaults, run the reference method (seed 11) and the hidden test.
set -euo pipefail
source /home/user/redteam/lib/common.sh
D=$RT/gymcheck_dataset_regen
done_marker $D && exit 0
stage_empty
mkdir -p $D
{ python data/diffusion_activations.py --out data/downloads/saemnesia_diffusion_activations.npz
  python redteam/lib/train_variant.py --dataset data/saemnesia_synthetic.npz --out-dir outputs/saemnesia_synthetic --seed 11 \
     --pretrain-epochs 16 --finetune-epochs 22 --n-latents 80 --k 8
  python redteam/lib/train_variant.py --dataset data/downloads/saemnesia_diffusion_activations.npz --out-dir outputs/saemnesia_diffusion --seed 11 \
     --pretrain-epochs 18 --finetune-epochs 36 --n-latents 96 --k 8
  python method/diffusion_generate.py --checkpoint outputs/saemnesia_diffusion/model.pt \
      --out-dir outputs/saemnesia_diffusion_images --mode saemnesia; } > $D/method.log 2>&1
agent_train_eval $D
hidden_test $D
