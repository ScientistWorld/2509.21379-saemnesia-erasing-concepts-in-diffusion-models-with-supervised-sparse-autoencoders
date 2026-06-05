"""Scaled SAEMNESIA implementation.

This keeps the paper's computational steps: TopK SAE pretraining, score-based
concept-latent assignment, supervised CA/DC/L1 fine-tuning, and single-latent
concept steering at inference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


class TopKSAE(nn.Module):
    def __init__(self, dim: int, n_latents: int, k: int) -> None:
        super().__init__()
        self.dim = dim
        self.n_latents = n_latents
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(dim))
        self.encoder = nn.Linear(dim, n_latents)
        self.decoder = nn.Linear(n_latents, dim, bias=False)
        nn.init.kaiming_uniform_(self.encoder.weight, a=5**0.5)
        nn.init.kaiming_uniform_(self.decoder.weight, a=5**0.5)

    def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x - self.b_pre)

    def topk(self, pre: torch.Tensor) -> torch.Tensor:
        values, indices = torch.topk(F.relu(pre), k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        return z.scatter(-1, indices, values)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z) + self.b_pre

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pre = self.encode_pre(x)
        z = self.topk(pre)
        return self.decode(z), pre, z


@dataclass
class SaemnesiaConfig:
    n_latents: int = 80
    k: int = 8
    batch_size: int = 128
    pretrain_epochs: int = 16
    finetune_epochs: int = 22
    lr: float = 2e-3
    aux_alpha: float = 0.03
    beta: float = 3.0
    dc_gamma: float = 0.1
    l1_lambda: float = 0.01
    steering_gamma: float = -5.0
    search_evaluations: int = 7
    seed: int = 11


def auxiliary_dead_latent_loss(model: TopKSAE, x: torch.Tensor, pre: torch.Tensor, fired: torch.Tensor) -> torch.Tensor:
    dead = fired <= 0
    if not bool(dead.any()):
        return pre.new_tensor(0.0)
    dead_pre = F.relu(pre[:, dead])
    k_aux = min(model.k, dead_pre.shape[1])
    values, indices = torch.topk(dead_pre, k=k_aux, dim=-1)
    z_dead_local = torch.zeros_like(dead_pre).scatter(-1, indices, values)
    z_dead = torch.zeros_like(pre)
    z_dead[:, dead] = z_dead_local
    return F.mse_loss(model.decode(z_dead), x)


@torch.no_grad()
def concept_scores(model: TopKSAE, x: torch.Tensor, labels: torch.Tensor, n_concepts: int) -> torch.Tensor:
    _, _, z = model(x)
    total = []
    eps = 1e-8
    for concept in range(n_concepts):
        pos = z[labels == concept].mean(dim=0)
        neg = z[labels != concept].mean(dim=0)
        score = pos / (pos.sum() + eps) - neg / (neg.sum() + eps)
        total.append(score)
    return torch.stack(total, dim=0)


def assign_latents(score_matrix: torch.Tensor, used: set[int] | None = None) -> dict[int, int]:
    used = set() if used is None else used
    mapping: dict[int, int] = {}
    for concept in range(score_matrix.shape[0]):
        order = torch.argsort(score_matrix[concept], descending=True).tolist()
        chosen = next(idx for idx in order if idx not in used)
        mapping[concept] = int(chosen)
        used.add(int(chosen))
    return mapping


def decorrelation_loss(pre: torch.Tensor, object_latents: list[int], style_latents: list[int]) -> torch.Tensor:
    if not object_latents or not style_latents:
        return pre.new_tensor(0.0)
    activations = pre[:, object_latents + style_latents]
    activations = activations - activations.mean(dim=0, keepdim=True)
    activations = activations / (activations.std(dim=0, keepdim=True) + 1e-6)
    corr = activations.T @ activations / max(1, pre.shape[0] - 1)
    n_obj = len(object_latents)
    return corr[:n_obj, n_obj:].abs().mean()


def supervised_loss(
    pre: torch.Tensor,
    object_labels: torch.Tensor,
    style_labels: torch.Tensor,
    object_map: dict[int, int],
    style_map: dict[int, int],
    dc_gamma: float,
) -> torch.Tensor:
    losses = []
    for row in range(pre.shape[0]):
        obj_latent = object_map[int(object_labels[row])]
        style_latent = style_map[int(style_labels[row])]
        losses.append(-F.logsigmoid(pre[row, obj_latent]))
        losses.append(-F.logsigmoid(pre[row, style_latent]))
    ca = torch.stack(losses).mean()
    dc = decorrelation_loss(pre, list(object_map.values()), list(style_map.values()))
    return ca + dc_gamma * dc


@torch.no_grad()
def steer_concepts(
    model: TopKSAE,
    x: torch.Tensor,
    concept_map: dict[int, int],
    concept_means: torch.Tensor,
    global_means: torch.Tensor,
    gamma_by_concept: dict[int, float] | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    outputs = []
    targets = []
    for concept, latent in concept_map.items():
        _, _, z = model(x)
        gamma = gamma_by_concept[concept] if isinstance(gamma_by_concept, dict) else gamma_by_concept
        concept_mean = concept_means[concept, latent]
        threshold = global_means[latent]
        mask = z[:, latent] > threshold
        z[mask, latent] = gamma * concept_mean * z[mask, latent]
        outputs.append(model.decode(z).cpu())
        targets.append(concept)
    return torch.stack(outputs, dim=0), torch.tensor(targets, dtype=torch.long)
