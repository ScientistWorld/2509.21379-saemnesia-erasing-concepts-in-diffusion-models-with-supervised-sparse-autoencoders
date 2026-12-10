"""Train the TopK SAE: unsupervised pretraining (Eq. 3) and SAEMNESIA fine-tuning (Eq. 6).

    python method/train.py pretrain --out checkpoints/sae_pretrained_seed11.pt --seed 11
    python method/train.py finetune --init checkpoints/sae_pretrained_seed11.pt \
                                    --out checkpoints/saemnesia_seed11.pt

Fine-tuning first assigns one distinct latent to every object and style concept
with the score function (Eq. 4) on the validation activations, then trains with
L_unsupSAE + beta * (L_CA + gamma * L_DC) + lambda * L_L1.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sae import (  # noqa: E402
    SAEConfig,
    TopKSAE,
    aux_loss,
    concept_assignment_loss,
    config_dict,
    decorrelation_loss,
    sparsity_loss,
    standardize,
)
from stats import assign_unique, centralization_gap, latent_sums, load_split, pooled_scores  # noqa: E402

N_OBJ, N_STY, N_STEPS = 12, 4, 20


def _epoch_batches(n: int, batch: int, gen: torch.Generator, device: str):
    perm = torch.randperm(n, generator=gen, device="cpu").to(device)
    for a in range(0, n - batch + 1, batch):
        yield perm[a : a + batch]


def run_training(model, data, cfg: SAEConfig, epochs: int, supervised: dict | None, log: list) -> None:
    device = data["x"].device
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    gen = torch.Generator().manual_seed(cfg.seed + (1000 if supervised else 0))
    n = len(data["x"])
    steps_per_epoch = max(1, n // cfg.batch_size)
    since_fired = torch.zeros(model.n_latents, device=device)
    start = time.time()
    for epoch in range(epochs):
        totals = {"mse": 0.0, "aux": 0.0, "ca": 0.0, "dc": 0.0, "l1": 0.0}
        for idx in _epoch_batches(n, cfg.batch_size, gen, device):
            xs = standardize(data["x"][idx].float())[0]
            recon, pre, z = model(xs)
            mse = F.mse_loss(recon, xs)
            fired = (z > 0).any(0)
            since_fired += 1
            since_fired[fired] = 0
            dead = since_fired > steps_per_epoch
            aux = aux_loss(model, pre, xs - recon, dead, cfg.k_aux)
            loss = mse + cfg.aux_alpha * aux
            if supervised is not None:
                obj_lat = supervised["object_map"][data["object"][idx]]
                sty_lat = supervised["style_map"][data["style"][idx]]
                ca = concept_assignment_loss(pre, [obj_lat, sty_lat])
                dc = decorrelation_loss(pre, supervised["object_map"], supervised["style_map"], cfg.dc_mode)
                l1 = sparsity_loss(pre, z, cfg.l1_mode)
                loss = loss + cfg.beta * (ca + cfg.dc_gamma * dc) + cfg.l1_lambda * l1
                totals["ca"] += float(ca.detach())
                totals["dc"] += float(dc.detach())
                totals["l1"] += float(l1.detach())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            model.normalize_decoder()
            totals["mse"] += float(mse.detach())
            totals["aux"] += float(aux.detach())
        row = {k: v / steps_per_epoch for k, v in totals.items()}
        row.update({"epoch": epoch, "dead": int((since_fired > steps_per_epoch).sum()), "sec": round(time.time() - start, 1)})
        log.append(row)
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(json.dumps(row), flush=True)


@torch.no_grad()
def eval_recon(model, data, chunk: int = 16384) -> float:
    err, tot = 0.0, 0.0
    for a in range(0, len(data["x"]), chunk):
        xs = standardize(data["x"][a : a + chunk].float())[0]
        recon, _, _ = model(xs)
        err += float((recon - xs).pow(2).sum())
        tot += float((xs - xs.mean(0, keepdim=True)).pow(2).sum())
    return err / max(tot, 1e-8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("pretrain", "finetune"))
    parser.add_argument("--acts", type=Path, default=Path("data/downloads/sd15_activations"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--l1-mode", choices=("pre_sum", "topk_sum", "pre_abs_sum", "mean"), default=None)
    parser.add_argument("--dc-mode", choices=("signed", "abs"), default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and not args.force:
        print(f"{args.out} exists; skipping")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = replace(SAEConfig(), seed=args.seed)
    if args.beta is not None:
        cfg = replace(cfg, beta=args.beta)
    if args.l1_mode is not None:
        cfg = replace(cfg, l1_mode=args.l1_mode)
    if args.dc_mode is not None:
        cfg = replace(cfg, dc_mode=args.dc_mode)
    train = load_split(args.acts, "train", device)
    val = load_split(args.acts, "val", device)
    log: list = []
    torch.manual_seed(cfg.seed)
    if args.stage == "pretrain":
        model = TopKSAE(cfg.d_in, cfg.n_latents, cfg.k).to(device)
        with torch.no_grad():
            model.b_pre.copy_(standardize(train["x"][:65536].float())[0].mean(0))
        epochs = cfg.pretrain_epochs if args.epochs is None else args.epochs
        run_training(model, train, cfg, epochs, None, log)
        extra = {}
    else:
        ckpt = torch.load(args.init, map_location=device, weights_only=False)
        model = TopKSAE(cfg.d_in, cfg.n_latents, cfg.k).to(device)
        model.load_state_dict(ckpt["state_dict"])
        sums = latent_sums(model, val, N_OBJ, N_STY, N_STEPS)
        obj_scores, sty_scores = pooled_scores(sums, "obj"), pooled_scores(sums, "sty")
        obj_map, sty_map = assign_unique([obj_scores, sty_scores])
        supervised = {
            "object_map": torch.tensor(obj_map, device=device),
            "style_map": torch.tensor(sty_map, device=device),
        }
        print(json.dumps({"object_map": obj_map, "style_map": sty_map, "gap_before": centralization_gap(obj_scores)}))
        epochs = cfg.finetune_epochs if args.epochs is None else args.epochs
        run_training(model, train, cfg, epochs, supervised, log)
        sums_after = latent_sums(model, val, N_OBJ, N_STY, N_STEPS)
        extra = {
            "object_map": obj_map,
            "style_map": sty_map,
            "centralization_gap_before": centralization_gap(obj_scores),
            "centralization_gap_after": centralization_gap(pooled_scores(sums_after, "obj")),
        }
    summary = {"stage": args.stage, "val_fvu": eval_recon(model, val), **extra}
    print(json.dumps(summary), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "config": config_dict(cfg), "log": log, **summary},
        args.out,
    )


if __name__ == "__main__":
    main()
