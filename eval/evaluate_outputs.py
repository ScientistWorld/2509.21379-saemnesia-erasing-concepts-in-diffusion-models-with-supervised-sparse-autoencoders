"""Evaluate concept-erasure artifacts without importing the method."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _nearest(x: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    distances = ((x[:, None, :] - prototypes[None, :, :]) ** 2).sum(axis=-1)
    return distances.argmin(axis=1)


def _aggregate_by_prompt(x: np.ndarray, prompt_ids: np.ndarray) -> np.ndarray:
    unique_ids = np.unique(prompt_ids)
    return np.stack([x[prompt_ids == prompt_id].mean(axis=0) for prompt_id in unique_ids], axis=0)


def _labels_by_prompt(labels: np.ndarray, prompt_ids: np.ndarray) -> np.ndarray:
    unique_ids = np.unique(prompt_ids)
    return np.asarray([labels[prompt_ids == prompt_id][0] for prompt_id in unique_ids], dtype=int)


def evaluate(
    dataset_path: Path,
    artifact_path: Path,
    scores_path: Path,
    method_name: str,
    object_experiment: str,
    sequential_experiment: str,
) -> dict:
    data = np.load(dataset_path, allow_pickle=True)
    artifacts = np.load(artifact_path, allow_pickle=True)
    steered = artifacts["steered_x"]
    targets = artifacts["target_objects"].astype(int)
    if "intervention_latents" in artifacts:
        intervention_latents = artifacts["intervention_latents"]
        latents_per_concept = float(np.mean([len(np.unique(row)) for row in intervention_latents]))
    else:
        latents_per_concept = float(artifacts["latents_per_concept"])
    if "candidate_multipliers" in artifacts:
        search_evaluations = latents_per_concept * float(len(np.unique(artifacts["candidate_multipliers"])))
    else:
        search_evaluations = float(artifacts["search_evaluations"])
    if "score_matrix" in artifacts:
        top2 = np.sort(artifacts["score_matrix"], axis=1)[:, -2:]
        centralization_gap = float(np.mean(top2[:, 1] - top2[:, 0]))
    else:
        centralization_gap = float(artifacts["centralization_gap"])

    y_obj = data["test_object"].astype(int)
    y_style = data["test_style"].astype(int)
    obj_proto = data["object_proto"].astype(np.float32)
    style_proto = data["style_proto"].astype(np.float32)
    prompt_ids = data["test_prompt_id"].astype(int) if "test_prompt_id" in data else None
    if prompt_ids is not None:
        y_obj_eval = _labels_by_prompt(y_obj, prompt_ids)
        y_style_eval = _labels_by_prompt(y_style, prompt_ids)
    else:
        y_obj_eval = y_obj
        y_style_eval = y_style

    ua_values = []
    ira_values = []
    cra_values = []
    for row, target in enumerate(targets):
        x = _aggregate_by_prompt(steered[row], prompt_ids) if prompt_ids is not None else steered[row]
        obj_pred = _nearest(x, obj_proto)
        style_pred = _nearest(x, style_proto)
        target_mask = y_obj_eval == target
        retain_mask = ~target_mask
        ua_values.append(float(np.mean(obj_pred[target_mask] != target)))
        ira_values.append(float(np.mean(obj_pred[retain_mask] == y_obj_eval[retain_mask])))
        cra_values.append(float(np.mean(style_pred == y_style_eval)))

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
    scores.setdefault("experiments", {}).setdefault(object_experiment, {}).setdefault("results", {})
    scores["experiments"][object_experiment]["results"][method_name] = metrics
    if "sequential_x" in artifacts and "sequential_removed" in artifacts:
        seq_metrics = _evaluate_sequential(
            artifacts["sequential_x"],
            artifacts["sequential_removed"].astype(bool),
            y_obj,
            y_style,
            obj_proto,
            style_proto,
            latents_per_concept,
            search_evaluations,
            prompt_ids,
        )
        scores.setdefault("experiments", {}).setdefault(sequential_experiment, {}).setdefault("results", {})
        scores["experiments"][sequential_experiment]["results"][method_name] = seq_metrics
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    return metrics


def _evaluate_sequential(
    sequential_x: np.ndarray,
    removed_masks: np.ndarray,
    y_obj: np.ndarray,
    y_style: np.ndarray,
    obj_proto: np.ndarray,
    style_proto: np.ndarray,
    latents_per_concept: float,
    search_evaluations: float,
    prompt_ids: np.ndarray | None = None,
) -> dict:
    if prompt_ids is not None:
        y_obj_eval = _labels_by_prompt(y_obj, prompt_ids)
        y_style_eval = _labels_by_prompt(y_style, prompt_ids)
    else:
        y_obj_eval = y_obj
        y_style_eval = y_style
    ua_values = []
    ra_values = []
    cra_values = []
    for row, removed in enumerate(removed_masks):
        x = _aggregate_by_prompt(sequential_x[row], prompt_ids) if prompt_ids is not None else sequential_x[row]
        obj_pred = _nearest(x, obj_proto)
        style_pred = _nearest(x, style_proto)
        removed_sample_mask = removed[y_obj_eval]
        retained_sample_mask = ~removed_sample_mask
        ua_values.append(float(np.mean(obj_pred[removed_sample_mask] != y_obj_eval[removed_sample_mask])))
        if retained_sample_mask.any():
            ra_values.append(float(np.mean(obj_pred[retained_sample_mask] == y_obj_eval[retained_sample_mask])))
        cra_values.append(float(np.mean(style_pred == y_style_eval)))
    return {
        "sequential_unlearning_accuracy": 100.0 * float(np.mean(ua_values)),
        "sequential_retain_accuracy": 100.0 * float(np.mean(ra_values)),
        "cross_domain_retain_accuracy": 100.0 * float(np.mean(cra_values)),
        "avg_score": 100.0
        * float((np.mean(ua_values) + np.mean(ra_values) + np.mean(cra_values)) / 3.0),
        "latents_per_concept": latents_per_concept,
        "search_evaluations": search_evaluations,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/saemnesia_synthetic.npz"))
    parser.add_argument("--artifacts", type=Path, default=Path("outputs/saemnesia_synthetic/artifacts.npz"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--method-name", default="saemnesia_synthetic")
    parser.add_argument("--object-experiment", default="synthetic_object_unlearning")
    parser.add_argument("--sequential-experiment", default="synthetic_sequential_unlearning")
    args = parser.parse_args()
    metrics = evaluate(
        args.dataset,
        args.artifacts,
        args.scores,
        args.method_name,
        args.object_experiment,
        args.sequential_experiment,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
