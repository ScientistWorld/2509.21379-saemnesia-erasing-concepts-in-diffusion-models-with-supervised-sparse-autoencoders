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


def _nearest(x: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    distances = ((x[:, None, :] - prototypes[None, :, :]) ** 2).sum(dim=-1)
    return distances.argmin(dim=1)


@torch.no_grad()
def _select_multipliers(
    model: TopKSAE,
    val_x: torch.Tensor,
    val_object: torch.Tensor,
    val_style: torch.Tensor,
    object_proto: torch.Tensor,
    style_proto: torch.Tensor,
    object_map: dict[int, int],
    concept_means: torch.Tensor,
    global_means: torch.Tensor,
    candidates: tuple[float, ...],
) -> dict[int, float]:
    selected: dict[int, float] = {}
    n_objects = len(object_map)
    for concept in range(n_objects):
        best_gamma = candidates[0]
        best_score = -1.0
        latent = object_map[concept]
        for gamma in candidates:
            _, _, z = model(val_x)
            mask = z[:, latent] > global_means[latent]
            z[mask, latent] = gamma * concept_means[concept, latent] * z[mask, latent]
            x_hat = model.decode(z)
            obj_pred = _nearest(x_hat, object_proto)
            style_pred = _nearest(x_hat, style_proto)
            target_mask = val_object == concept
            retain_mask = ~target_mask
            ua = (obj_pred[target_mask] != concept).float().mean()
            ira = (obj_pred[retain_mask] == val_object[retain_mask]).float().mean()
            cra = (style_pred == val_style).float().mean()
            score = float(((ua + ira + cra) / 3.0).item())
            if score > best_score:
                best_score = score
                best_gamma = gamma
        selected[concept] = float(best_gamma)
    return selected


@torch.no_grad()
def _sequential_steering(
    model: TopKSAE,
    x: torch.Tensor,
    object_map: dict[int, int],
    concept_means: torch.Tensor,
    global_means: torch.Tensor,
    gamma_by_concept: dict[int, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    outputs = []
    masks = []
    removed: list[int] = []
    for concept in range(len(object_map)):
        removed.append(concept)
        _, _, z = model(x)
        mask_row = torch.zeros(len(object_map), dtype=torch.int64)
        for removed_concept in removed:
            latent = object_map[removed_concept]
            active = z[:, latent] > global_means[latent]
            z[active, latent] = (
                gamma_by_concept[removed_concept]
                * concept_means[removed_concept, latent]
                * z[active, latent]
            )
            mask_row[removed_concept] = 1
        outputs.append(model.decode(z).cpu())
        masks.append(mask_row)
    return torch.stack(outputs, dim=0), torch.stack(masks, dim=0)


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
    object_proto = torch.tensor(data["object_proto"], dtype=torch.float32)
    style_proto = torch.tensor(data["style_proto"], dtype=torch.float32)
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

    multiplier_candidates = (-1.0, -2.0, -5.0, -10.0, -20.0, -40.0, -80.0)

    for _ in range(config.finetune_epochs):
        for x, obj, style in loader:
            recon, pre, z = model(x)
            fired += (z > 0).any(dim=0).float()
            unsup = F.mse_loss(recon, x) + config.aux_alpha * auxiliary_dead_latent_loss(model, x, pre, fired)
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
        global_means = val_z.mean(dim=0)
        gamma_by_concept = _select_multipliers(
            model,
            val_x,
            val_object,
            val_style,
            object_proto,
            style_proto,
            object_map,
            concept_means,
            global_means,
            multiplier_candidates,
        )
        steered_x, target_objects = steer_concepts(
            model, test_x, object_map, concept_means, global_means, gamma_by_concept
        )
        sequential_x, sequential_removed = _sequential_steering(
            model, test_x, object_map, concept_means, global_means, gamma_by_concept
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "dim": train_x.shape[1],
            "n_latents": config.n_latents,
            "k": config.k,
            "object_map": object_map,
            "style_map": style_map,
            "concept_means": concept_means.cpu(),
            "global_means": global_means.cpu(),
            "gamma_by_concept": gamma_by_concept,
            "objects": [str(x) for x in data["objects"].tolist()],
            "styles": [str(x) for x in data["styles"].tolist()],
        },
        out_dir / "model.pt",
    )
    np.savez_compressed(
        out_dir / "artifacts.npz",
        steered_x=steered_x.numpy(),
        target_objects=target_objects.numpy(),
        sequential_x=sequential_x.numpy(),
        sequential_removed=sequential_removed.numpy(),
        intervention_latents=np.asarray([[object_map[concept]] for concept in range(n_objects)], dtype=np.int64),
        candidate_multipliers=np.asarray(multiplier_candidates, dtype=np.float32),
        score_matrix=object_scores_after.cpu().numpy().astype(np.float32),
        centralization_gap=np.asarray(centralization_gap, dtype=np.float32),
        latents_per_concept=np.asarray(1.0, dtype=np.float32),
        search_evaluations=np.asarray(float(config.search_evaluations), dtype=np.float32),
        recon_mse=np.asarray(recon_mse, dtype=np.float32),
    )
    summary = {
        "object_map": object_map,
        "style_map": style_map,
        "gamma_by_concept": gamma_by_concept,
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
