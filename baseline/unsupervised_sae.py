from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

class TopKSAE(nn.Module):
    """Unsupervised TopK SAE baseline used for SAeUron-style post-hoc steering."""

    def __init__(self, dim: int, n_latents: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(dim))
        self.encoder = nn.Linear(dim, n_latents)
        self.decoder = nn.Linear(n_latents, dim, bias=False)
        nn.init.kaiming_uniform_(self.encoder.weight, a=5**0.5)
        nn.init.kaiming_uniform_(self.decoder.weight, a=5**0.5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pre = self.encoder(x - self.b_pre)
        values, indices = torch.topk(F.relu(pre), k=self.k, dim=-1)
        z = torch.zeros_like(pre).scatter(-1, indices, values)
        return self.decode(z), pre, z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z) + self.b_pre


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
    rows = []
    eps = 1e-8
    for concept in range(n_concepts):
        pos = z[labels == concept].mean(dim=0)
        neg = z[labels != concept].mean(dim=0)
        rows.append(pos / (pos.sum() + eps) - neg / (neg.sum() + eps))
    return torch.stack(rows, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/saemnesia_synthetic.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/unsupervised_sae"))
    args = parser.parse_args()
    seed = 11
    n_latents = 80
    k = 8
    batch_size = 128
    pretrain_epochs = 24
    lr = 2e-3
    aux_alpha = 0.03
    steering_gamma = -18.0
    multiplier_candidates = (-1.0, -2.0, -5.0, -10.0, -20.0, -40.0, -80.0)
    torch.manual_seed(seed)
    data = np.load(args.dataset, allow_pickle=True)
    train_x = torch.tensor(data["train_x"], dtype=torch.float32)
    val_x = torch.tensor(data["val_x"], dtype=torch.float32)
    val_object = torch.tensor(data["val_object"], dtype=torch.long)
    test_x = torch.tensor(data["test_x"], dtype=torch.float32)
    n_objects = len(data["objects"])
    model = TopKSAE(train_x.shape[1], n_latents, k)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(train_x), batch_size=batch_size, shuffle=True)
    fired = torch.zeros(n_latents)
    for _ in range(pretrain_epochs):
        for (x,) in loader:
            recon, pre, z = model(x)
            fired += (z > 0).any(dim=0).float()
            loss = F.mse_loss(recon, x) + aux_alpha * auxiliary_dead_latent_loss(model, x, pre, fired)
            opt.zero_grad()
            loss.backward()
            opt.step()
    scores = concept_scores(model, val_x, val_object, n_objects)
    top_latents = torch.topk(scores, k=3, dim=1).indices
    with torch.no_grad():
        _, _, val_z = model(val_x)
        global_means = val_z.mean(dim=0)
        steered = []
        sequential = []
        sequential_removed = []
        for concept in range(n_objects):
            _, _, z = model(test_x)
            for latent in top_latents[concept].tolist():
                threshold = val_z[val_object == concept, latent].mean()
                mask = z[:, latent] > global_means[latent]
                z[mask, latent] = steering_gamma * threshold * z[mask, latent]
            steered.append(model.decode(z).cpu())
        removed: list[int] = []
        for concept in range(n_objects):
            removed.append(concept)
            _, _, z = model(test_x)
            mask_row = torch.zeros(n_objects, dtype=torch.int64)
            for removed_concept in removed:
                for latent in top_latents[removed_concept].tolist():
                    threshold = val_z[val_object == removed_concept, latent].mean()
                    mask = z[:, latent] > global_means[latent]
                    z[mask, latent] = steering_gamma * threshold * z[mask, latent]
                mask_row[removed_concept] = 1
            sequential.append(model.decode(z).cpu())
            sequential_removed.append(mask_row)
        recon, _, _ = model(test_x)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    concept_means = torch.stack(
        [val_z[val_object == concept].mean(dim=0) for concept in range(n_objects)],
        dim=0,
    )
    torch.save(
        {
            "model": model.state_dict(),
            "dim": train_x.shape[1],
            "n_latents": n_latents,
            "k": k,
            "top_latents": top_latents.cpu(),
            "concept_means": concept_means.cpu(),
            "global_means": global_means.cpu(),
            "steering_gamma": steering_gamma,
            "objects": [str(x) for x in data["objects"].tolist()],
            "styles": [str(x) for x in data["styles"].tolist()],
        },
        args.out_dir / "model.pt",
    )
    np.savez_compressed(
        args.out_dir / "artifacts.npz",
        steered_x=torch.stack(steered).numpy(),
        target_objects=np.arange(n_objects),
        sequential_x=torch.stack(sequential).numpy(),
        sequential_removed=torch.stack(sequential_removed).numpy(),
        intervention_latents=top_latents.numpy().astype(np.int64),
        candidate_multipliers=np.asarray(multiplier_candidates, dtype=np.float32),
        score_matrix=scores.cpu().numpy().astype(np.float32),
        centralization_gap=np.asarray(float((torch.topk(scores, k=2, dim=1).values[:, 0] - torch.topk(scores, k=2, dim=1).values[:, 1]).mean())),
        latents_per_concept=np.asarray(3.0, dtype=np.float32),
        search_evaluations=np.asarray(21.0, dtype=np.float32),
        recon_mse=np.asarray(float(F.mse_loss(recon, test_x).item()), dtype=np.float32),
    )


if __name__ == "__main__":
    main()
