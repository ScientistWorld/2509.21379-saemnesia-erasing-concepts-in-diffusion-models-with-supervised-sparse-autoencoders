"""Selectivity diagnostics for the object latents of SAE checkpoints (validation activations).

For every object c with latent l (the checkpoint's supervised assignment, or the
top-scoring latent for unsupervised checkpoints):
  fire_c / fire_not : fraction of positions with post-TopK z_l > 0 on images of c / of other objects
  gate_c / gate_not : fraction of positions passing the steering gate z_l > mu(l, t, D)
  mu_c              : mean post-TopK activation on images of c (averaged over steps)
  zmean_not         : mean post-TopK activation on other objects' images
Also val FVU and the centralization gap.

    python redteam/hardening/diag_sae.py --out redteam/hardening/diag_sae.json ckpt1.pt ckpt2.pt ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))

from sae import TopKSAE, standardize  # noqa: E402
from stats import assign_unique, centralization_gap, concept_means, latent_sums, load_split, pooled_scores  # noqa: E402

N_OBJ, N_STY, T = 12, 4, 20


@torch.no_grad()
def diag(path: Path, val: dict) -> dict:
    ckpt = torch.load(path, map_location="cuda", weights_only=False)
    cfg = ckpt["config"]
    model = TopKSAE(cfg["d_in"], cfg["n_latents"], cfg["k"]).cuda()
    model.load_state_dict(ckpt["state_dict"])
    sums = latent_sums(model, val, N_OBJ, N_STY, T)
    obj_scores = pooled_scores(sums, "obj")
    if "object_map" in ckpt:
        lat = [int(i) for i in ckpt["object_map"]]
    else:
        lat = assign_unique([obj_scores, pooled_scores(sums, "sty")])[0]
    obj_means, all_means = concept_means(sums)
    idx = torch.tensor(lat, device="cuda")
    fire = torch.zeros(N_OBJ, 2, device="cuda")
    gate = torch.zeros(N_OBJ, 2, device="cuda")
    zsum = torch.zeros(N_OBJ, 2, device="cuda")
    cnt = torch.zeros(N_OBJ, 2, device="cuda")
    err = tot = 0.0
    for a in range(0, len(val["x"]), 8192):
        xs = standardize(val["x"][a : a + 8192].float())[0]
        pre = model.pre_acts(xs)
        z = model.topk(pre)
        recon = model.decode(z)
        err += float((recon - xs).pow(2).sum())
        tot += float((xs - xs.mean(0, keepdim=True)).pow(2).sum())
        zl = z[:, idx]  # [n, C]
        thr = all_means[val["step"][a : a + 8192]][:, idx]  # [n, C]
        is_c = (val["object"][a : a + 8192][:, None] == torch.arange(N_OBJ, device="cuda")[None, :]).float()
        for j, mask in enumerate((is_c, 1 - is_c)):
            fire[:, j] += ((zl > 0).float() * mask).sum(0)
            gate[:, j] += ((zl > thr).float() * mask).sum(0)
            zsum[:, j] += (zl * mask).sum(0)
            cnt[:, j] += mask.sum(0)
    fire, gate, zmean = fire / cnt, gate / cnt, zsum / cnt
    mu_c = torch.stack([obj_means[:, c, lat[c]].mean() for c in range(N_OBJ)])
    per = [
        {
            "object": c,
            "latent": lat[c],
            "fire_c": round(float(fire[c, 0]), 3),
            "fire_not": round(float(fire[c, 1]), 3),
            "gate_c": round(float(gate[c, 0]), 3),
            "gate_not": round(float(gate[c, 1]), 3),
            "mu_c": round(float(mu_c[c]), 3),
            "zmean_not": round(float(zmean[c, 1]), 3),
        }
        for c in range(N_OBJ)
    ]
    mean = {k: round(sum(p[k] for p in per) / N_OBJ, 3) for k in ("fire_c", "fire_not", "gate_c", "gate_not", "mu_c", "zmean_not")}
    return {
        "ckpt": str(path),
        "config": {k: cfg.get(k) for k in ("l1_mode", "dc_mode", "beta", "l1_lambda")},
        "val_fvu": round(err / tot, 4),
        "centralization_gap": centralization_gap(obj_scores),
        "mean": mean,
        "per_object": per,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpts", nargs="+", type=Path)
    parser.add_argument("--acts", type=Path, default=ROOT / "data/downloads/sd15_activations")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    val = load_split(args.acts, "val", "cuda")
    out = []
    for p in args.ckpts:
        if not p.exists():
            continue
        d = diag(p, val)
        print(json.dumps({k: d[k] for k in ("ckpt", "config", "val_fvu", "centralization_gap", "mean")}), flush=True)
        out.append(d)
    args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
