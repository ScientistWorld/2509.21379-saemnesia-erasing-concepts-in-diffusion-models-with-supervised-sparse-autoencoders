"""TopK sparse autoencoder with the SAEMNESIA objective (paper Eqs. 1-9).

Inputs are standardized per vector (mean 0, std 1 over channels) before the
SAE, as in SAeUron's SD autoencoders; decoder columns are kept at unit norm.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class SAEConfig:
    d_in: int = 1280
    n_latents: int = 5120  # expansion factor 4
    k: int = 32
    k_aux: int = 256
    aux_alpha: float = 1.0 / 32.0
    lr: float = 4e-4
    batch_size: int = 4096
    pretrain_epochs: int = 100
    finetune_epochs: int = 50
    beta: float = 3.0  # weight of the supervised loss (paper 6.10)
    dc_gamma: float = 0.1  # weight of the decorrelation term (paper 6.10)
    l1_lambda: float = 0.01  # weight of the sparsity term (paper 6.10)
    # L1 on the latent activations v (Eq. 6). The paper does not give the
    # normalisation; "pre_sum" is the L1 norm of ReLU(v) per sample (summed over
    # latents, averaged over the batch), "topk_sum" the same on post-TopK codes,
    # "pre_abs_sum" uses |v|, "mean" averages over latents too (5120x weaker).
    l1_mode: str = "topk_sum"  # picked by the visible-search sweep (redteam/hardening/l1_sweep.json)
    dc_mode: str = "signed"  # Eq. 9 as written (signed Pearson); "abs" uses |rho|
    seed: int = 11


def standardize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = x.mean(dim=-1, keepdim=True)
    centered = x - mean
    std = centered.std(dim=-1, keepdim=True) + 1e-5
    return centered / std, mean, std


class TopKSAE(nn.Module):
    def __init__(self, d_in: int, n_latents: int, k: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_latents = n_latents
        self.k = k
        w_dec = torch.randn(d_in, n_latents)
        w_dec = w_dec / w_dec.norm(dim=0, keepdim=True)
        self.W_dec = nn.Parameter(w_dec)
        self.W_enc = nn.Parameter(w_dec.t().clone())
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.b_pre = nn.Parameter(torch.zeros(d_in))

    def pre_acts(self, xs: torch.Tensor) -> torch.Tensor:
        """Pre-activation logits v (before ReLU / TopK)."""
        return (xs - self.b_pre) @ self.W_enc.t() + self.b_enc

    def topk(self, pre: torch.Tensor) -> torch.Tensor:
        values, indices = torch.topk(F.relu(pre), k=self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, indices, values)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec.t() + self.b_pre

    def forward(self, xs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pre = self.pre_acts(xs)
        z = self.topk(pre)
        return self.decode(z), pre, z

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.data /= self.W_dec.data.norm(dim=0, keepdim=True).clamp_min(1e-8)


def aux_loss(model: TopKSAE, pre: torch.Tensor, residual: torch.Tensor, dead: torch.Tensor, k_aux: int) -> torch.Tensor:
    """AuxK loss: reconstruct the residual with the top-k_aux dead latents."""
    n_dead = int(dead.sum())
    if n_dead == 0:
        return pre.new_zeros(())
    masked = pre.masked_fill(~dead[None, :], float("-inf"))
    values, indices = torch.topk(masked, k=min(k_aux, n_dead), dim=-1)
    z_aux = torch.zeros_like(pre).scatter(-1, indices, F.relu(values))
    recon = z_aux @ model.W_dec.t()
    return F.mse_loss(recon, residual.detach()) / residual.detach().pow(2).mean().clamp_min(1e-8)


def concept_assignment_loss(pre: torch.Tensor, latent_for_label: list[torch.Tensor]) -> torch.Tensor:
    """Eq. 8: mean over present concepts of -log sigmoid(v_{i_c})."""
    terms = [-F.logsigmoid(pre.gather(1, idx[:, None]).squeeze(1)) for idx in latent_for_label]
    return torch.stack(terms, dim=0).mean()


def sparsity_loss(pre: torch.Tensor, z: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "pre_sum":
        return F.relu(pre).sum(-1).mean()
    if mode == "topk_sum":
        return z.sum(-1).mean()
    if mode == "pre_abs_sum":
        return pre.abs().sum(-1).mean()
    if mode == "mean":
        return F.relu(pre).mean()
    raise ValueError(mode)


def decorrelation_loss(pre: torch.Tensor, group_a: torch.Tensor, group_b: torch.Tensor, mode: str = "signed") -> torch.Tensor:
    """Eq. 9: mean Pearson correlation between latents of two concept groups."""
    a = pre[:, group_a]
    b = pre[:, group_b]
    a = (a - a.mean(0, keepdim=True)) / (a.std(0, keepdim=True) + 1e-6)
    b = (b - b.mean(0, keepdim=True)) / (b.std(0, keepdim=True) + 1e-6)
    corr = a.t() @ b / max(1, pre.shape[0] - 1)
    if mode == "abs":
        corr = corr.abs()
    return corr.mean()


def config_dict(cfg: SAEConfig) -> dict:
    return asdict(cfg)
