"""Synthetic cross-attention-like activation dataset for SAEMNESIA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


OBJECTS = ["bears", "cats", "flowers", "frogs", "rabbits", "waterfalls"]
STYLES = ["cubism", "impressionism", "watercolor", "sketch"]


def _orthogonal_matrix(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    raw = rng.normal(size=(cols, cols))
    q, _ = np.linalg.qr(raw)
    return q[:rows].astype(np.float32)


def make_dataset(
    out_path: Path,
    *,
    dim: int = 64,
    train_per_pair: int = 48,
    val_per_pair: int = 12,
    test_per_pair: int = 24,
    seed: int = 7,
) -> None:
    rng = np.random.default_rng(seed)
    n_objects = len(OBJECTS)
    n_styles = len(STYLES)
    basis = _orthogonal_matrix(rng, n_objects + n_styles + 10, dim)
    object_proto = basis[:n_objects] * 3.0
    style_proto = basis[n_objects : n_objects + n_styles] * 1.8

    nuisance = basis[n_objects + n_styles :]
    object_mixing = rng.normal(0.0, 0.35, size=(n_objects, nuisance.shape[0])).astype(np.float32)
    style_mixing = rng.normal(0.0, 0.25, size=(n_styles, nuisance.shape[0])).astype(np.float32)
    object_proto = object_proto + object_mixing @ nuisance
    style_proto = style_proto + style_mixing @ nuisance

    def split(count_per_pair: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        obj_ids: list[int] = []
        style_ids: list[int] = []
        for obj in range(n_objects):
            for style in range(n_styles):
                for _ in range(count_per_pair):
                    obj_scale = rng.normal(1.0, 0.18)
                    style_scale = rng.normal(1.0, 0.18)
                    interaction = 0.20 * (object_proto[obj] * style_proto[style])
                    noise = rng.normal(0.0, 0.42, size=dim)
                    x = obj_scale * object_proto[obj] + style_scale * style_proto[style] + interaction + noise
                    xs.append(x.astype(np.float32))
                    obj_ids.append(obj)
                    style_ids.append(style)
        order = rng.permutation(len(xs))
        return (
            np.stack(xs, axis=0)[order],
            np.asarray(obj_ids, dtype=np.int64)[order],
            np.asarray(style_ids, dtype=np.int64)[order],
        )

    train_x, train_object, train_style = split(train_per_pair)
    val_x, val_object, val_style = split(val_per_pair)
    test_x, test_object, test_style = split(test_per_pair)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        train_x=train_x,
        train_object=train_object,
        train_style=train_style,
        val_x=val_x,
        val_object=val_object,
        val_style=val_style,
        test_x=test_x,
        test_object=test_object,
        test_style=test_style,
        object_proto=object_proto.astype(np.float32),
        style_proto=style_proto.astype(np.float32),
        objects=np.asarray(OBJECTS),
        styles=np.asarray(STYLES),
        seed=np.asarray(seed),
    )
    metadata = {
        "dim": dim,
        "objects": OBJECTS,
        "styles": STYLES,
        "train_samples": int(train_x.shape[0]),
        "val_samples": int(val_x.shape[0]),
        "test_samples": int(test_x.shape[0]),
        "seed": seed,
    }
    out_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/saemnesia_synthetic.npz"))
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--train-per-pair", type=int, default=48)
    parser.add_argument("--val-per-pair", type=int, default=12)
    parser.add_argument("--test-per-pair", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    make_dataset(
        args.out,
        dim=args.dim,
        train_per_pair=args.train_per_pair,
        val_per_pair=args.val_per_pair,
        test_per_pair=args.test_per_pair,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
