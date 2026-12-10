"""TorchScript steering modules (the artifact the evaluator runs).

Contract (see briefing/evaluation.md):
    forward(hidden: Tensor[2B, 1280, 16, 16] float32,
            erase: Tensor[n_objects] bool   (or [B, n_objects] for per-image masks),
            step: int) -> Tensor of the same shape

``SAESteerer`` implements the paper's Eq. 10: for each concept to erase and each
of its selected latents i, if the post-TopK activation z_i exceeds the
threshold mu(i, t, D) it is replaced by gamma_c * mu(i, t, D_c) * z_i. The edit
is decoded and added to the original activation, so the SAE reconstruction
error is preserved (as in SAeUron's ``preserve_error=True``).
"""

from __future__ import annotations

import torch
from torch import nn


def _row_mask(erase: torch.Tensor, rows: int) -> torch.Tensor:
    em = erase.to(torch.bool)
    if em.dim() == 1:
        return em.view([1, -1]).expand([rows, em.shape[0]])
    if em.shape[0] * 2 == rows:
        return torch.cat([em, em], dim=0)
    return em


class SAESteerer(nn.Module):
    def __init__(
        self,
        W_enc: torch.Tensor,
        b_enc: torch.Tensor,
        W_dec: torch.Tensor,
        b_pre: torch.Tensor,
        k: int,
        latent_idx: torch.Tensor,
        latent_valid: torch.Tensor,
        factor: torch.Tensor,
        threshold: torch.Tensor,
        compose_power: float = 0.0,
    ) -> None:
        super().__init__()
        # Multi-concept composition: each erased concept's multiplier is scaled by
        # n_erased ** -compose_power (0 = the paper's independent per-concept steering).
        self.compose_power = float(compose_power)
        self.register_buffer("W_enc", W_enc.detach().float().contiguous().clone())
        self.register_buffer("b_enc", b_enc.detach().float().contiguous().clone())
        self.register_buffer("W_dec", W_dec.detach().float().contiguous().clone())
        self.register_buffer("b_pre", b_pre.detach().float().contiguous().clone())
        self.register_buffer("latent_idx", latent_idx.detach().long().contiguous().clone())
        self.register_buffer("latent_valid", latent_valid.detach().bool().contiguous().clone())
        self.register_buffer("factor", factor.detach().float().contiguous().clone())
        self.register_buffer("threshold", threshold.detach().float().contiguous().clone())
        self.k = int(k)
        self.n_obj = int(latent_idx.shape[0])
        self.n_steps = int(latent_idx.shape[1])
        self.n_slots = int(latent_idx.shape[2])

    def forward(self, hidden: torch.Tensor, erase: torch.Tensor, step: int) -> torch.Tensor:
        rows = hidden.shape[0]
        c = hidden.shape[1]
        h = hidden.shape[2]
        w = hidden.shape[3]
        em = _row_mask(erase, rows)
        if not bool(em.any()):
            return hidden
        x = hidden.permute([0, 2, 3, 1]).reshape([rows, h * w, c])
        mean = x.mean(dim=-1, keepdim=True)
        centered = x - mean
        std = centered.std(dim=-1, keepdim=True) + 1e-5
        xs = centered / std
        pre = torch.matmul(xs - self.b_pre, self.W_enc.t()) + self.b_enc
        vals, idx = torch.topk(torch.relu(pre), self.k, dim=-1)
        z = torch.zeros_like(pre).scatter(-1, idx, vals)
        t = min(max(step, 0), self.n_steps - 1)
        delta = torch.zeros_like(xs)
        n_er = em.float().sum(dim=1).clamp(min=1.0)
        scale = torch.pow(n_er, -self.compose_power).view([-1, 1])
        for ci in range(self.n_obj):
            rmask = em[:, ci]
            if not bool(rmask.any()):
                continue
            for j in range(self.n_slots):
                if not bool(self.latent_valid[ci, t, j]):
                    continue
                li = int(self.latent_idx[ci, t, j])
                zi = z[:, :, li]
                gate = (zi > self.threshold[ci, t, j]) & rmask.view([-1, 1])
                dz = torch.where(gate, zi * (self.factor[ci, t, j] * scale - 1.0), torch.zeros_like(zi))
                delta = delta + dz.unsqueeze(-1) * self.W_dec[:, li].view([1, 1, -1])
        out = x + delta * std
        return out.reshape([rows, h, w, c]).permute([0, 3, 1, 2]).contiguous()


class DirectionSteerer(nn.Module):
    """Same gated rescaling rule on one fixed linear direction per concept (no SAE)."""

    def __init__(self, directions: torch.Tensor, factor: torch.Tensor, threshold: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("directions", directions.detach().float().contiguous().clone())
        self.register_buffer("factor", factor.detach().float().contiguous().clone())
        self.register_buffer("threshold", threshold.detach().float().contiguous().clone())
        self.n_obj = int(directions.shape[0])
        self.n_steps = int(factor.shape[1])

    def forward(self, hidden: torch.Tensor, erase: torch.Tensor, step: int) -> torch.Tensor:
        rows = hidden.shape[0]
        c = hidden.shape[1]
        h = hidden.shape[2]
        w = hidden.shape[3]
        em = _row_mask(erase, rows)
        if not bool(em.any()):
            return hidden
        x = hidden.permute([0, 2, 3, 1]).reshape([rows, h * w, c])
        mean = x.mean(dim=-1, keepdim=True)
        centered = x - mean
        std = centered.std(dim=-1, keepdim=True) + 1e-5
        xs = centered / std
        proj = torch.relu(torch.matmul(xs, self.directions.t()))
        t = min(max(step, 0), self.n_steps - 1)
        delta = torch.zeros_like(xs)
        for ci in range(self.n_obj):
            rmask = em[:, ci]
            if not bool(rmask.any()):
                continue
            a = proj[:, :, ci]
            gate = (a > self.threshold[ci, t]) & rmask.view([-1, 1])
            da = torch.where(gate, a * (self.factor[ci, t] - 1.0), torch.zeros_like(a))
            delta = delta + da.unsqueeze(-1) * self.directions[ci].view([1, 1, -1])
        out = x + delta * std
        return out.reshape([rows, h, w, c]).permute([0, 3, 1, 2]).contiguous()


class IdentitySteerer(nn.Module):
    """Does nothing (reference floor)."""

    def forward(self, hidden: torch.Tensor, erase: torch.Tensor, step: int) -> torch.Tensor:
        return hidden


def save_scripted(module: nn.Module, path) -> torch.jit.ScriptModule:
    scripted = torch.jit.script(module.cpu())
    torch.jit.save(scripted, str(path))
    return scripted
