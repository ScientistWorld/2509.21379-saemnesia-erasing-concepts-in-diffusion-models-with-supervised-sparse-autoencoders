"""Evaluate concept-erasure artifacts without importing the method."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _nearest(x: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    distances = ((x[:, None, :] - prototypes[None, :, :]) ** 2).sum(axis=-1)
    return distances.argmin(axis=1)


def evaluate(dataset_path: Path, artifact_path: Path, scores_path: Path, method_name: str) -> dict:
    data = np.load(dataset_path, allow_pickle=True)
    artifacts = np.load(artifact_path, allow_pickle=True)
    steered = artifacts["steered_x"]
    targets = artifacts["target_objects"].astype(int)
    latents_per_concept = float(artifacts["latents_per_concept"])
    search_evaluations = float(artifacts["search_evaluations"])
    centralization_gap = float(artifacts["centralization_gap"])

    y_obj = data["test_object"].astype(int)
    y_style = data["test_style"].astype(int)
    obj_proto = data["object_proto"].astype(np.float32)
    style_proto = data["style_proto"].astype(np.float32)

    ua_values = []
    ira_values = []
    cra_values = []
    for row, target in enumerate(targets):
        x = steered[row]
        obj_pred = _nearest(x, obj_proto)
        style_pred = _nearest(x, style_proto)
        target_mask = y_obj == target
        retain_mask = ~target_mask
        ua_values.append(float(np.mean(obj_pred[target_mask] != target)))
        ira_values.append(float(np.mean(obj_pred[retain_mask] == y_obj[retain_mask])))
        cra_values.append(float(np.mean(style_pred == y_style)))

    metrics = {
        "unlearning_accuracy": 100.0 * float(np.mean(ua_values)),
        "in_domain_retain_accuracy": 100.0 * float(np.mean(ira_values)),
        "cross_domain_retain_accuracy": 100.0 * float(np.mean(cra_values)),
        "avg_score": 100.0 * float(np.mean(ua_values + ira_values + cra_values)),
        "centralization_gap": centralization_gap,
        "latents_per_concept": latents_per_concept,
        "search_evaluations": search_evaluations,
    }
    if scores_path.exists():
        scores = json.loads(scores_path.read_text(encoding="utf-8"))
    else:
        scores = {"experiments": {}}
    scores.setdefault("experiments", {}).setdefault("synthetic_object_unlearning", {}).setdefault("results", {})
    scores["experiments"]["synthetic_object_unlearning"]["results"][method_name] = metrics
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/saemnesia_synthetic.npz"))
    parser.add_argument("--artifacts", type=Path, default=Path("outputs/saemnesia_synthetic/artifacts.npz"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--method-name", default="saemnesia_synthetic")
    args = parser.parse_args()
    metrics = evaluate(args.dataset, args.artifacts, args.scores, args.method_name)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
