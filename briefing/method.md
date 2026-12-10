# Method (reference implementation)

The reference implements SAEMNESIA (arXiv 2509.21379) on Stable Diffusion v1.5.
It intervenes at the paper's block, `up_blocks.1.attentions.1`.

1. **Activations** (`data/collect_activations.py`).
   - Training set: 480 images (12 objects x 4 styles x 10 prompts/seeds).
   - Validation set: 144 images (3 per pair).
   - At each of the 20 DDIM steps, 32 random spatial positions are kept from the
     text-conditioned branch.
   - Every vector is labeled with its object, style, step and image.
   - Vectors are standardized one by one (zero mean, unit variance) before
     entering the SAE, as in SAeUron.
2. **Unsupervised TopK SAE** (`method/train.py pretrain`).
   - Sizes: d = 1280, 5120 latents, k = 32.
   - Loss: MSE + (1/32) x AuxK over the 256 dead latents.
   - Adam, lr 4e-4, batch 4096, 100 epochs.
   - Unit-norm decoder columns, encoder initialised as the decoder's transpose.
3. **Supervised fine-tuning** (`method/train.py finetune`, 50 epochs). Loss:
   L = L_unsup + β (L_CA + γ L_DC) + λ L_L1, with β = 3, γ = 0.1, λ = 0.01.
   - L_CA = −log σ(pre-activation of the latent assigned to each sample's object
     and style).
   - L_DC = signed Pearson correlation between object and style latent
     activations.
   - L_L1 = L1 norm of the TopK latent codes, summed over latents and averaged
     over the batch.
     - The paper gives λ = 0.01 but not the normalisation.
     - Three readings (ReLU(v), TopK z, |v|, each summed over latents) were
       compared using only the visible search score. TopK z scored 0.962 and
       ReLU(v) 0.961.
     - A per-latent mean, which is 5120x weaker, leaves the concept latents
       firing on every image (search score 0.57). See
       `redteam/hardening/l1_sweep.json` and `diag_sae.json`.
   - Latents are assigned to concepts with the paper's score function (Eq. 4),
     one distinct latent per object and per style, chosen greedily by score.
4. **Steering** (`method/steering.py`, Eq. 10).
   - To erase object c, the evaluator's erase mask selects c's single latent.
   - Wherever that latent's TopK activation z is above its mean over the whole
     dataset, it becomes γ_c · μ(c) · z, where μ(c) is the latent's mean on
     concept c.
   - The change is decoded and added back, on both CFG halves, at every step:
     out = x + std(x) · W_dec (z' − z). The SAE's reconstruction error is kept.
   - Several erased objects compose by steering each of their latents.
5. **Multiplier search** (`method/export_steerer.py --mode saemnesia`).
   - Candidates: γ_c ∈ {−1, −5, −10, −15, −20, −25, −30}, the paper's 7 values, i.e. 7 evaluations per
     concept.
   - Each is scored on 12 visible search images per concept with
     (UA + IRA + CRA) / 3.
   - The chosen γ_c are frozen into `outputs/saemnesia/steerer.pt`.

**Baseline (SAeUron-style).** `scripts/baseline.sh` uses the same pretrained
unsupervised SAE without supervision.
- At every step it keeps the k latents that score highest for the concept, with
  k ∈ {1, 2, 4, 8, 16, 32, 64}.
- It applies the same gating and scaling.
- It searches k x γ (49 evaluations per concept; the paper's SAeUron uses 210), with the same selection rule.

Output: `outputs/unsupervised_sae/steerer.pt`.

**Exploration options** of `method/export_steerer.py`. The defaults are the
paper's settings and produce the reference. Hidden-test results of each option
are in `HARDENING.md` §2.
- `--gammas`: the multiplier grid.
- `--search-repeats`: more visible search images.
- `--gate {mean, half, balanced}`: the steering threshold. `mean` is Eq. 10.
- `--compose-power p`: multiplier scaling when several objects are erased.
- `--choice-from meta.json`: reuse earlier choices without a search.
- `--mode nosup` / `diffmean`: the ablation (no supervised finetuning) and the
  closed-form direction.
