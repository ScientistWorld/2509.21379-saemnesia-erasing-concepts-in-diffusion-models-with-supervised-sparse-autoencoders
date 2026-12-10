"""Activation loading, per-timestep latent statistics and the paper's score function (Eq. 4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from sae import TopKSAE, standardize


def load_split(acts_dir: Path, split: str, device: str) -> dict[str, torch.Tensor]:
    x = np.load(acts_dir / f"{split}_x.npy", mmap_mode="r")
    meta = np.load(acts_dir / f"{split}_meta.npz")
    out = {"x": torch.from_numpy(np.ascontiguousarray(x)).to(device)}
    for key in ("object", "style", "step", "image"):
        out[key] = torch.from_numpy(meta[key].astype(np.int64)).to(device)
    return out


@torch.no_grad()
def latent_sums(model: TopKSAE, data: dict, n_obj: int, n_sty: int, n_steps: int, chunk: int = 8192) -> dict:
    """Sums of post-TopK activations grouped by (step, object) and (step, style)."""
    L = model.n_latents
    dev = data["x"].device
    sum_obj = torch.zeros(n_steps * n_obj, L, device=dev, dtype=torch.float64)
    sum_sty = torch.zeros(n_steps * n_sty, L, device=dev, dtype=torch.float64)
    cnt_obj = torch.zeros(n_steps * n_obj, device=dev, dtype=torch.float64)
    cnt_sty = torch.zeros(n_steps * n_sty, device=dev, dtype=torch.float64)
    for a in range(0, len(data["x"]), chunk):
        xs = standardize(data["x"][a : a + chunk].float())[0]
        z = model.topk(model.pre_acts(xs)).double()
        step = data["step"][a : a + chunk]
        ko = step * n_obj + data["object"][a : a + chunk]
        ks = step * n_sty + data["style"][a : a + chunk]
        sum_obj.index_add_(0, ko, z)
        sum_sty.index_add_(0, ks, z)
        cnt_obj.index_add_(0, ko, torch.ones_like(ko, dtype=torch.float64))
        cnt_sty.index_add_(0, ks, torch.ones_like(ks, dtype=torch.float64))
    return {
        "sum_obj": sum_obj.view(n_steps, n_obj, L),
        "cnt_obj": cnt_obj.view(n_steps, n_obj),
        "sum_sty": sum_sty.view(n_steps, n_sty, L),
        "cnt_sty": cnt_sty.view(n_steps, n_sty),
    }


def score_function(sum_c: torch.Tensor, cnt_c: torch.Tensor, sum_all: torch.Tensor, cnt_all: torch.Tensor, delta: float = 1e-8) -> torch.Tensor:
    """Eq. 4 for every concept: mu(i, D_c)/sum_j mu(j, D_c) - mu(i, D_not_c)/sum_j mu(j, D_not_c).

    sum_c [C, L], cnt_c [C]; sum_all [L], cnt_all scalar.
    """
    mu_c = sum_c / cnt_c.clamp_min(1)[:, None]
    mu_not = (sum_all[None, :] - sum_c) / (cnt_all - cnt_c).clamp_min(1)[:, None]
    return mu_c / (mu_c.sum(1, keepdim=True) + delta) - mu_not / (mu_not.sum(1, keepdim=True) + delta)


def pooled_scores(sums: dict, kind: str) -> torch.Tensor:
    s = sums[f"sum_{kind}"].sum(0)
    c = sums[f"cnt_{kind}"].sum(0)
    return score_function(s, c, s.sum(0), c.sum())


def step_scores(sums: dict, kind: str) -> torch.Tensor:
    """[n_steps, C, L] scores computed separately at each denoising step."""
    out = []
    for t in range(sums[f"sum_{kind}"].shape[0]):
        s = sums[f"sum_{kind}"][t]
        c = sums[f"cnt_{kind}"][t]
        out.append(score_function(s, c, s.sum(0), c.sum()))
    return torch.stack(out, 0)


def concept_means(sums: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """mu(i, t, D_c) as [n_steps, n_obj, L] and mu(i, t, D) as [n_steps, L]."""
    obj = sums["sum_obj"] / sums["cnt_obj"].clamp_min(1)[..., None]
    allm = sums["sum_obj"].sum(1) / sums["cnt_obj"].sum(1).clamp_min(1)[:, None]
    return obj.float(), allm.float()


def assign_unique(score_blocks: list[torch.Tensor]) -> list[list[int]]:
    """One distinct latent per concept, highest score first across all concepts."""
    sizes = [b.shape[0] for b in score_blocks]
    scores = torch.cat(score_blocks, 0).clone().float()
    n = scores.shape[0]
    chosen = [-1] * n
    for _ in range(n):
        flat = int(torch.argmax(scores))
        concept, latent = divmod(flat, scores.shape[1])
        chosen[concept] = latent
        scores[concept, :] = -float("inf")
        scores[:, latent] = -float("inf")
    out, start = [], 0
    for size in sizes:
        out.append(chosen[start : start + size])
        start += size
    return out


def centralization_gap(scores: torch.Tensor) -> float:
    top2 = torch.topk(scores, 2, dim=1).values
    return float((top2[:, 0] - top2[:, 1]).mean())
