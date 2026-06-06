from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def _feature_tensor(output: object) -> torch.Tensor:
    """Normalize CLIP feature API differences across Transformers versions."""
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    if isinstance(output, dict):
        for key in ("text_embeds", "image_embeds", "pooler_output", "last_hidden_state"):
            value = output.get(key)
            if torch.is_tensor(value):
                return value[:, 0] if key == "last_hidden_state" and value.ndim == 3 else value
    for attr in ("text_embeds", "image_embeds", "pooler_output", "last_hidden_state"):
        value = getattr(output, attr, None)
        if torch.is_tensor(value):
            return value[:, 0] if attr == "last_hidden_state" and value.ndim == 3 else value
    raise TypeError(f"Unsupported CLIP feature output type: {type(output)!r}")


def _projection_dim(model: CLIPModel) -> int | None:
    for name in ("text_projection", "visual_projection"):
        projection = getattr(model, name, None)
        out_features = getattr(projection, "out_features", None)
        if isinstance(out_features, int):
            return out_features
    projection_dim = getattr(model.config, "projection_dim", None)
    return int(projection_dim) if projection_dim is not None else None


def _project_if_needed(model: CLIPModel, features: torch.Tensor, projection_name: str) -> torch.Tensor:
    projection_dim = _projection_dim(model)
    if projection_dim is None or features.shape[-1] == projection_dim:
        return features
    projection = getattr(model, projection_name, None)
    if projection is None:
        return features
    return projection(features)


def _text_features(model: CLIPModel, text_inputs: object) -> torch.Tensor:
    features = _feature_tensor(model.get_text_features(**text_inputs))
    return _project_if_needed(model, features, "text_projection")


def _image_features(model: CLIPModel, image_inputs: object) -> torch.Tensor:
    features = _feature_tensor(model.get_image_features(**image_inputs))
    return _project_if_needed(model, features, "visual_projection")


def _normalize(features: torch.Tensor) -> torch.Tensor:
    return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _clip_logits(
    model: CLIPModel,
    processor: CLIPProcessor,
    images: list[Image.Image],
    labels: list[str],
    templates: list[str],
    device: str,
    batch_size: int,
) -> np.ndarray:
    text = [template.format(label=label) for label in labels for template in templates]
    text_inputs = processor(text=text, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        text_features = _normalize(_text_features(model, text_inputs))
    text_features = text_features.reshape(len(labels), len(templates), -1).mean(dim=1)
    text_features = _normalize(text_features)

    rows: list[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        chunk = images[start : start + batch_size]
        inputs = processor(images=chunk, return_tensors="pt").to(device)
        with torch.no_grad():
            image_features = _normalize(_image_features(model, inputs))
            logits = image_features @ text_features.T
        rows.append(logits.cpu().numpy())
    return np.concatenate(rows, axis=0)


def _retain_margin(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    true_logits = logits[np.arange(len(labels)), labels]
    other_logits = logits.copy()
    other_logits[np.arange(len(labels)), labels] = -np.inf
    nearest_other = other_logits.max(axis=1)
    return true_logits - nearest_other


def _unlearn_margin(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    target_logits = logits[np.arange(len(targets)), targets]
    other_logits = logits.copy()
    other_logits[np.arange(len(targets)), targets] = -np.inf
    nearest_other = other_logits.max(axis=1)
    return nearest_other - target_logits


def evaluate(
    images_dir: Path,
    clip_dir: Path,
    scores_path: Path,
    method_name: str,
    experiment: str,
) -> dict[str, float]:
    records = [json.loads(line) for line in (images_dir / "images.jsonl").read_text(encoding="utf-8").splitlines()]
    images = [Image.open(images_dir / record["image"]).convert("RGB") for record in records]
    objects = sorted({(int(record["object"]), record["object_name"]) for record in records})
    styles = sorted({(int(record["style"]), record["style_name"]) for record in records})
    object_names = [name for _, name in objects]
    style_names = [name for _, name in styles]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(clip_dir, local_files_only=True).to(device)
    processor = CLIPProcessor.from_pretrained(clip_dir, local_files_only=True)
    model.eval()

    object_logits = _clip_logits(
        model,
        processor,
        images,
        object_names,
        ["a photo of a {label}", "an image of a {label}", "a picture of a {label}"],
        device,
        batch_size=16,
    )
    style_logits = _clip_logits(
        model,
        processor,
        images,
        style_names,
        ["a {label} artwork", "a {label} style image", "a picture in {label} style"],
        device,
        batch_size=16,
    )
    object_pred = object_logits.argmax(axis=1)
    style_pred = style_logits.argmax(axis=1)

    y_obj = np.asarray([int(record["object"]) for record in records], dtype=int)
    y_style = np.asarray([int(record["style"]) for record in records], dtype=int)
    targets = np.asarray([int(record["target_object"]) for record in records], dtype=int)
    target_mask = y_obj == targets
    retain_mask = ~target_mask

    metrics = {
        "unlearning_accuracy": 100.0 * float(np.mean(object_pred[target_mask] != y_obj[target_mask])),
        "in_domain_retain_accuracy": 100.0 * float(np.mean(object_pred[retain_mask] == y_obj[retain_mask])),
        "cross_domain_retain_accuracy": 100.0 * float(np.mean(style_pred == y_style)),
        "unlearning_clip_margin": float(np.mean(_unlearn_margin(object_logits[target_mask], y_obj[target_mask]))),
        "in_domain_retain_clip_margin": float(np.mean(_retain_margin(object_logits[retain_mask], y_obj[retain_mask]))),
        "cross_domain_retain_clip_margin": float(np.mean(_retain_margin(style_logits, y_style))),
    }
    metrics["avg_score"] = float(
        (metrics["unlearning_accuracy"] + metrics["in_domain_retain_accuracy"] + metrics["cross_domain_retain_accuracy"])
        / 3.0
    )

    if scores_path.exists():
        scores = json.loads(scores_path.read_text(encoding="utf-8"))
    else:
        scores = {"experiments": {}}
    scores.setdefault("experiments", {}).setdefault(experiment, {}).setdefault("results", {})
    scores["experiments"][experiment]["results"][method_name] = metrics
    scores_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--clip-dir", type=Path, default=Path("data/downloads/clip-vit-large-patch14"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--experiment", default="tiny_diffusion_image_unlearning")
    args = parser.parse_args()
    metrics = evaluate(args.images_dir, args.clip_dir, args.scores, args.method_name, args.experiment)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
