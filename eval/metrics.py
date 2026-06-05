"""Method-agnostic metrics for SAEMNESIA-style reproduction artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence
import math


Matrix = Sequence[Sequence[float | int]]


@dataclass(frozen=True)
class PredictionRecord:
    """One method output row used to compute unlearning/retain accuracy."""

    sample_id: str
    concept: str
    true_label: str
    predicted_label: str
    target_concept: str | None = None
    split: str | None = None

    @property
    def is_correct(self) -> bool:
        return self.true_label == self.predicted_label

    @property
    def is_unlearn_target(self) -> bool:
        return self.target_concept is not None and self.concept == self.target_concept


def concept_latent_scores(
    latent_activations: Matrix,
    concept_labels: Matrix,
    *,
    delta: float = 1e-8,
) -> list[list[float]]:
    """Compute positive-vs-negative concept-latent correspondence scores."""

    z = _as_float_matrix(latent_activations, "latent_activations")
    labels = _as_float_matrix(concept_labels, "concept_labels")
    _check_same_rows(z, labels)
    num_concepts = len(labels[0])
    num_latents = len(z[0])
    scores = [[math.nan for _ in range(num_latents)] for _ in range(num_concepts)]

    for concept_idx in range(num_concepts):
        positive_rows = [row_idx for row_idx, row in enumerate(labels) if row[concept_idx] > 0.5]
        negative_rows = [row_idx for row_idx, row in enumerate(labels) if row[concept_idx] <= 0.5]
        if not positive_rows or not negative_rows:
            continue
        for latent_idx in range(num_latents):
            positive_mean = _mean(z[row_idx][latent_idx] for row_idx in positive_rows)
            negative_mean = _mean(z[row_idx][latent_idx] for row_idx in negative_rows)
            scores[concept_idx][latent_idx] = positive_mean / (negative_mean + delta)
    return scores


def centralization_metrics(
    latent_activations: Matrix,
    concept_labels: Matrix,
    concepts: Sequence[str],
    *,
    assignments: Mapping[str, int] | None = None,
) -> dict[str, object]:
    """Summarize whether each concept is concentrated in one latent."""

    z = _as_float_matrix(latent_activations, "latent_activations")
    scores = concept_latent_scores(z, concept_labels)
    if len(scores) != len(concepts):
        raise ValueError("concept count must match concept_labels columns")

    per_concept: dict[str, dict[str, float | int]] = {}
    top1_scores: list[float] = []
    margins: list[float] = []
    mass_fractions: list[float] = []
    assignment_hits: list[float] = []

    for concept, row in zip(concepts, scores):
        finite_pairs = [(idx, value) for idx, value in enumerate(row) if math.isfinite(value)]
        if not finite_pairs:
            per_concept[concept] = _empty_concept_metrics()
            continue
        ranked = sorted(finite_pairs, key=lambda pair: pair[1], reverse=True)
        top_latent, top1 = ranked[0]
        top2 = ranked[1][1] if len(ranked) > 1 else 0.0
        positive_mass = sum(max(value, 0.0) for _, value in finite_pairs)
        mass_fraction = top1 / (positive_mass + 1e-8)
        margin = top1 - top2
        top1_scores.append(top1)
        margins.append(margin)
        mass_fractions.append(mass_fraction)
        if assignments and concept in assignments:
            assignment_hits.append(float(top_latent == int(assignments[concept])))
        per_concept[concept] = {
            "top_latent": int(top_latent),
            "top1_score": float(top1),
            "top2_score": float(top2),
            "score_margin": float(margin),
            "top1_mass_fraction": float(mass_fraction),
        }

    metrics: dict[str, object] = {
        "num_concepts": len(concepts),
        "num_latents": len(z[0]),
        "mean_top1_score": _safe_mean(top1_scores),
        "mean_score_margin": _safe_mean(margins),
        "mean_top1_mass_fraction": _safe_mean(mass_fractions),
        "per_concept": per_concept,
    }
    if assignment_hits:
        metrics["assignment_top1_accuracy"] = _safe_mean(assignment_hits)
    return metrics


def unlearning_retain_metrics(records: Sequence[PredictionRecord]) -> dict[str, float | int]:
    """Compute unlearning and retain accuracy from prediction records."""

    target_rows = [record for record in records if record.is_unlearn_target]
    retain_rows = [record for record in records if not record.is_unlearn_target]
    target_success = [record.predicted_label != record.true_label for record in target_rows]
    retain_success = [record.is_correct for record in retain_rows]
    return {
        "num_prediction_records": len(records),
        "num_unlearn_records": len(target_rows),
        "num_retain_records": len(retain_rows),
        "unlearning_accuracy": _safe_mean(target_success),
        "retain_accuracy": _safe_mean(retain_success),
    }


def _as_float_matrix(values: Matrix, name: str) -> list[list[float]]:
    matrix = [[float(value) for value in row] for row in values]
    if not matrix or not matrix[0]:
        raise ValueError(f"{name} must be a non-empty matrix")
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ValueError(f"{name} must be rectangular")
    return matrix


def _check_same_rows(left: Matrix, right: Matrix) -> None:
    if len(left) != len(right):
        raise ValueError("matrices must have the same row count")


def _empty_concept_metrics() -> dict[str, float | int]:
    return {
        "top_latent": -1,
        "top1_score": math.nan,
        "top2_score": math.nan,
        "score_margin": math.nan,
        "top1_mass_fraction": math.nan,
    }


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values)


def _safe_mean(values: Sequence[float | bool]) -> float:
    if not values:
        return math.nan
    return _mean(float(value) for value in values)
