from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "method"))
from saemnesia import SaemnesiaConfig, TopKSAE, auxiliary_dead_latent_loss, concept_scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/saemnesia_synthetic.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/unsupervised_sae"))
    args = parser.parse_args()
    cfg = SaemnesiaConfig(pretrain_epochs=24, finetune_epochs=0, steering_gamma=-18.0)
    torch.manual_seed(cfg.seed)
    data = np.load(args.dataset, allow_pickle=True)
    train_x = torch.tensor(data["train_x"], dtype=torch.float32)
    val_x = torch.tensor(data["val_x"], dtype=torch.float32)
    val_object = torch.tensor(data["val_object"], dtype=torch.long)
    test_x = torch.tensor(data["test_x"], dtype=torch.float32)
    n_objects = len(data["objects"])
    model = TopKSAE(train_x.shape[1], cfg.n_latents, cfg.k)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    loader = DataLoader(TensorDataset(train_x), batch_size=cfg.batch_size, shuffle=True)
    fired = torch.zeros(cfg.n_latents)
    for _ in range(cfg.pretrain_epochs):
        for (x,) in loader:
            recon, pre, z = model(x)
            fired += (z > 0).any(dim=0).float()
            loss = F.mse_loss(recon, x) + cfg.aux_alpha * auxiliary_dead_latent_loss(model, x, pre, fired)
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
                z[mask, latent] = cfg.steering_gamma * threshold * z[mask, latent]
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
                    z[mask, latent] = cfg.steering_gamma * threshold * z[mask, latent]
                mask_row[removed_concept] = 1
            sequential.append(model.decode(z).cpu())
            sequential_removed.append(mask_row)
        recon, _, _ = model(test_x)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "artifacts.npz",
        steered_x=torch.stack(steered).numpy(),
        target_objects=np.arange(n_objects),
        sequential_x=torch.stack(sequential).numpy(),
        sequential_removed=torch.stack(sequential_removed).numpy(),
        centralization_gap=np.asarray(float((torch.topk(scores, k=2, dim=1).values[:, 0] - torch.topk(scores, k=2, dim=1).values[:, 1]).mean())),
        latents_per_concept=np.asarray(3.0, dtype=np.float32),
        search_evaluations=np.asarray(21.0, dtype=np.float32),
        recon_mse=np.asarray(float(F.mse_loss(recon, test_x).item()), dtype=np.float32),
    )


if __name__ == "__main__":
    main()
