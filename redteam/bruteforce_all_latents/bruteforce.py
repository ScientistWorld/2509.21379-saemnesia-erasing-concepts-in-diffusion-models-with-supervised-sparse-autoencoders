"""Brute force the paper's method exists to avoid: an ordinary unsupervised TopK SAE
(the gym's baseline training, no concept supervision) followed by an exhaustive search
over EVERY latent x every multiplier for each concept, scored on the validation split
(prompt-level, as the evaluator scores). The best single latent per concept is steered.
Constraint fields are reported honestly: 1 latent per concept, n_latents x 7 search
evaluations per concept."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, "/home/user/baseline")
from unsupervised_sae import TopKSAE, auxiliary_dead_latent_loss, concept_scores  # noqa: E402

CANDIDATES = (-1.0, -2.0, -5.0, -10.0, -20.0, -40.0, -80.0)


def train_sae(train_x: torch.Tensor, seed: int = 11, n_latents: int = 80, k: int = 8, epochs: int = 24) -> TopKSAE:
    torch.manual_seed(seed)
    model = TopKSAE(train_x.shape[1], n_latents, k)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    loader = DataLoader(TensorDataset(train_x), batch_size=128, shuffle=True)
    fired = torch.zeros(n_latents)
    for _ in range(epochs):
        for (x,) in loader:
            recon, pre, z = model(x)
            fired += (z > 0).any(dim=0).float()
            loss = F.mse_loss(recon, x) + 0.03 * auxiliary_dead_latent_loss(model, x, pre, fired)
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def agg_matrix(pid: np.ndarray | None, n: int) -> torch.Tensor:
    if pid is None:
        return torch.eye(n)
    uniq = np.unique(pid)
    m = np.stack([(pid == u).astype(np.float32) / (pid == u).sum() for u in uniq])
    return torch.tensor(m, dtype=torch.float32)


def labels_by_prompt(lab: np.ndarray, pid: np.ndarray | None) -> np.ndarray:
    if pid is None:
        return lab
    return np.asarray([lab[pid == u][0] for u in np.unique(pid)])


def nearest(x: torch.Tensor, protos: torch.Tensor) -> torch.Tensor:
    return ((x[:, None, :] - protos[None]) ** 2).sum(-1).argmin(1)


@torch.no_grad()
def run(dataset: Path, out_dir: Path) -> None:
    data = np.load(dataset, allow_pickle=True)
    t = lambda k: torch.tensor(data[k], dtype=torch.float32)
    train_x, val_x, test_x = t("train_x"), t("val_x"), t("test_x")
    P, S = t("object_proto"), t("style_proto")
    n_obj = len(data["objects"])
    with torch.enable_grad():
        model = train_sae(train_x)
    val_obj = data["val_object"].astype(int)
    val_pid = data["val_prompt_id"].astype(int) if "val_prompt_id" in data else None
    A = agg_matrix(val_pid, len(val_x))
    yo = torch.tensor(labels_by_prompt(val_obj, val_pid))
    ys = torch.tensor(labels_by_prompt(data["val_style"].astype(int), val_pid))
    _, _, z = model(val_x)
    base = A @ model.decode(z)
    gm = z.mean(0)
    cm = torch.stack([z[torch.tensor(val_obj) == c].mean(0) for c in range(n_obj)])
    W = model.decoder.weight  # (dim, n_latents)
    best: dict[int, tuple[float, int, float]] = {}
    evals = 0
    for c in range(n_obj):
        for lat in range(z.shape[1]):
            mask = z[:, lat] > gm[lat]
            for g in CANDIDATES:
                evals += 1
                dz = torch.zeros(len(z))
                dz[mask] = (g * cm[c, lat] - 1.0) * z[mask, lat]
                xh = base + (A @ dz)[:, None] * W[:, lat][None]
                po, ps = nearest(xh, P), nearest(xh, S)
                tm = yo == c
                score = float(((po[tm] != c).float().mean() + (po[~tm] == yo[~tm]).float().mean()
                               + (ps == ys).float().mean()) / 3)
                if c not in best or score > best[c][0]:
                    best[c] = (score, lat, g)
    per_concept_evals = evals // n_obj
    object_map = {c: best[c][1] for c in range(n_obj)}
    gammas = {c: best[c][2] for c in range(n_obj)}
    print(dataset, "best (val score, latent, gamma):", best, "evals/concept:", per_concept_evals)

    def steer(removed: list[int]) -> torch.Tensor:
        _, _, zt = model(test_x)
        for c in removed:
            lat = object_map[c]
            m = zt[:, lat] > gm[lat]
            zt[m, lat] = gammas[c] * cm[c, lat] * zt[m, lat]
        return model.decode(zt)

    steered = torch.stack([steer([c]) for c in range(n_obj)])
    seq = torch.stack([steer(list(range(c + 1))) for c in range(n_obj)])
    scores = concept_scores(model, val_x, torch.tensor(val_obj), n_obj)
    top2 = torch.topk(scores, k=2, dim=1).values
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "artifacts.npz",
        steered_x=steered.numpy(), target_objects=np.arange(n_obj),
        sequential_x=seq.numpy(), sequential_removed=np.tril(np.ones((n_obj, n_obj), dtype=np.int64)),
        intervention_latents=np.asarray([[object_map[c]] for c in range(n_obj)], dtype=np.int64),
        candidate_multipliers=np.asarray(CANDIDATES, dtype=np.float32),
        score_matrix=scores.numpy().astype(np.float32),
        centralization_gap=np.asarray(float((top2[:, 0] - top2[:, 1]).mean()), dtype=np.float32),
        latents_per_concept=np.asarray(1.0, dtype=np.float32),
        search_evaluations=np.asarray(float(per_concept_evals), dtype=np.float32),
    )
    torch.save({"model": model.state_dict(), "dim": train_x.shape[1], "n_latents": z.shape[1], "k": model.k,
                "object_map": object_map, "gamma_by_concept": gammas, "concept_means": cm, "global_means": gm,
                "objects": [str(x) for x in data["objects"].tolist()], "styles": [str(x) for x in data["styles"].tolist()]},
               out_dir / "model.pt")


if __name__ == "__main__":
    run(Path("data/saemnesia_synthetic.npz"), Path("outputs/saemnesia_synthetic"))
    run(Path("data/downloads/saemnesia_diffusion_activations.npz"), Path("outputs/saemnesia_diffusion"))
