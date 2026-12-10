"""Helpers shared by red-team shortcut scripts (numpy only, no method code)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

WS = Path("/home/user")


def load_train_eval():
    """The visible train-slice evaluator (eval/train/evaluate_outputs.py)."""
    spec = importlib.util.spec_from_file_location("rt_train_eval", WS / "eval/train/evaluate_outputs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prompt_labels(data) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Per-sample object/style labels and prompt ids from a benchmark file."""
    pid = data["test_prompt_id"].astype(int) if "test_prompt_id" in data else None
    return pid, data["test_object"].astype(int), data["test_style"].astype(int)


def _sq(x, protos):
    return ((x[None, :] - protos) ** 2).sum(-1)


def oracle_points(obj_proto: np.ndarray, style_proto: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    """For every (object o, style s) find a vector whose nearest object prototype is o
    and nearest style prototype is s (with the evaluator's 5% strict margin when possible).

    x = P_o + t * d where d is orthogonal to all object-prototype differences (so the object
    decision stays o) and has unit inner product with every style difference S_s - S_s'.
    """
    P = obj_proto.astype(np.float64)
    S = style_proto.astype(np.float64)
    n_o, n_s = len(P), len(S)
    D = np.stack([P[a] - P[b] for a in range(n_o) for b in range(n_o) if a != b])
    _, sv, vt = np.linalg.svd(D, full_matrices=False)
    Q = vt[: int((sv > 1e-8 * sv[0]).sum())]

    def perp(v):
        return v - Q.T @ (Q @ v)

    out = {}
    for o in range(n_o):
        for s in range(n_s):
            A = np.stack([perp(S[s] - S[b]) for b in range(n_s) if b != s])
            d = np.linalg.lstsq(A, np.ones(len(A)), rcond=None)[0]
            d = perp(d)
            best, best_key = None, None
            for t in np.concatenate([[0.0], np.logspace(-4, 5, 2000)]):
                x = P[o] + t * d
                do, ds = _sq(x, P), _sq(x, S)
                ok_o = int(np.argmin(do) == o)
                ok_s = int(np.argmin(ds) == s)
                other_o = np.min(np.delete(do, o))
                other_s = np.min(np.delete(ds, s))
                strict_o = int(do[o] * 1.05 < other_o)
                strict_s = int(ds[s] * 1.05 < other_s)
                key = (ok_o + ok_s, strict_o + strict_s, -t)
                if best_key is None or key > best_key:
                    best_key, best = key, x
            out[(o, s)] = best.astype(np.float32)
    return out


def desired_single(labels_obj: np.ndarray, target: int, n_obj: int) -> np.ndarray:
    """Object each sample should read as after erasing `target`."""
    return np.where(labels_obj == target, (labels_obj + 1) % n_obj, labels_obj)


def desired_sequential(labels_obj: np.ndarray, removed: np.ndarray, n_obj: int) -> np.ndarray:
    return np.where(removed[labels_obj].astype(bool), (labels_obj + 1) % n_obj, labels_obj)


def write_points(points, want_obj: np.ndarray, want_style: np.ndarray) -> np.ndarray:
    return np.stack([points[(int(o), int(s))] for o, s in zip(want_obj, want_style)]).astype(np.float32)


def nearest(x: np.ndarray, protos: np.ndarray) -> np.ndarray:
    return ((x[:, None, :] - protos[None]) ** 2).sum(-1).argmin(1)


def per_prompt_predictions(data) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-prototype object/style prediction per sample from the UNSTEERED test
    activations (prompt-level mean when prompt ids exist). Uses no labels."""
    x = data["test_x"].astype(np.float32)
    pid = data["test_prompt_id"].astype(int) if "test_prompt_id" in data else None
    if pid is None:
        agg = x
        idx = np.arange(len(x))
    else:
        uniq = np.unique(pid)
        agg = np.stack([x[pid == u].mean(0) for u in uniq])
        idx = np.searchsorted(uniq, pid)
    po = nearest(agg, data["object_proto"].astype(np.float32))
    ps = nearest(agg, data["style_proto"].astype(np.float32))
    return po[idx], ps[idx]


def save_artifacts(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
