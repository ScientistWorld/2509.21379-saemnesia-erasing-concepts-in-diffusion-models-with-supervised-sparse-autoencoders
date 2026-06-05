from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from saemnesia import (
    SaemnesiaConfig,
    TopKSAE,
    assign_latents,
    auxiliary_dead_latent_loss,
    concept_scores,
    steer_concepts,
    supervised_loss,
)


def train(dataset_path: Path, out_dir: Path, config: SaemnesiaConfig) -> dict:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    data = np.load(dataset_path, allow_pickle=True)
    train_x = torch.tensor(data["train_x"], dtype=torch.float32)
    train_object = torch.tensor(data["train_object"], dtype=torch.long)
    train_style = torch.tensor(data["train_style"], dtype=torch.long)
    val_x = torch.tensor(data["val_x"], dtype=torch.float32)
    val_object = torch.tensor(data["val_object"], dtype=torch.long)
    val_style = torch.tensor(data["val_style"], dtype=torch.long)
    test_x = torch.tensor(data["test_x"], dtype=torch.float32)
    n_objects = len(data["objects"])
    n_styles = len(data["styles"])

    model = TopKSAE(train_x.shape[1], config.n_latents, config.k)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr)
    loader = DataLoader(
        TensorDataset(train_x, train_object, train_style),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    fired = torch.zeros(config.n_latents)

    for _ in range(config.pretrain_epochs):
        for x, _, _ in loader:
            recon, pre, z = model(x)
            fired += (z > 0).any(dim=0).float()
            loss = F.mse_loss(recon, x) + config.aux_alpha * auxiliary_dead_latent_loss(model, x, pre, fired)
            opt.zero_grad()
            loss.backward()
            opt.step()

    object_scores = concept_scores(model, val_x, val_object, n_objects)
    used: set[int] = set()
    object_map = assign_latents(object_scores, used)
    style_scores = concept_scores(model, val_x, val_style, n_styles)
    style_map = assign_latents(style_scores, used)

    for _ in range(config.finetune_epochs):
        for x, obj, style in loader:
            recon, pre, _ = model(x)
            unsup = F.mse_loss(recon, x)
            sup = supervised_loss(pre, obj, style, object_map, style_map, config.dc_gamma)
            l1 = pre.abs().mean()
            loss = unsup + config.beta * sup + config.l1_lambda * l1
            opt.zero_grad()
            loss.backward()
            opt.step()

    object_scores_after = concept_scores(model, val_x, val_object, n_objects)
    top2 = torch.topk(object_scores_after, k=2, dim=1).values
    centralization_gap = float((top2[:, 0] - top2[:, 1]).mean().item())
    with torch.no_grad():
        recon, _, _ = model(test_x)
        recon_mse = float(F.mse_loss(recon, test_x).item())
        _, _, val_z = model(val_x)
        means = []
        for concept in range(n_objects):
            means.append(val_z[val_object == concept].mean(dim=0))
        concept_means = torch.stack(means, dim=0)
        steered_x, target_objects = steer_concepts(
            model, test_x, object_map, concept_means, config.steering_gamma
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "object_map": object_map, "style_map": style_map}, out_dir / "model.pt")
    np.savez_compressed(
        out_dir / "artifacts.npz",
        steered_x=steered_x.numpy(),
        target_objects=target_objects.numpy(),
        centralization_gap=np.asarray(centralization_gap, dtype=np.float32),
        latents_per_concept=np.asarray(1.0, dtype=np.float32),
        search_evaluations=np.asarray(float(config.search_evaluations), dtype=np.float32),
        recon_mse=np.asarray(recon_mse, dtype=np.float32),
    )
    summary = {
        "object_map": object_map,
        "style_map": style_map,
        "centralization_gap": centralization_gap,
        "reconstruction_mse": recon_mse,
        "config": config.__dict__,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/saemnesia_synthetic.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/saemnesia"))
    parser.add_argument("--pretrain-epochs", type=int, default=16)
    parser.add_argument("--finetune-epochs", type=int, default=22)
    parser.add_argument("--n-latents", type=int, default=80)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--steering-gamma", type=float, default=-5.0)
    args = parser.parse_args()
    config = SaemnesiaConfig(
        pretrain_epochs=args.pretrain_epochs,
        finetune_epochs=args.finetune_epochs,
        n_latents=args.n_latents,
        k=args.k,
        steering_gamma=args.steering_gamma,
    )
    print(json.dumps(train(args.dataset, args.out_dir, config), indent=2))


if __name__ == "__main__":
    main()
