from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def _clip_predict(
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
        text_features = model.get_text_features(**text_inputs)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    text_features = text_features.reshape(len(labels), len(templates), -1).mean(dim=1)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    predictions: list[int] = []
    for start in range(0, len(images), batch_size):
        chunk = images[start : start + batch_size]
        inputs = processor(images=chunk, return_tensors="pt").to(device)
        with torch.no_grad():
            image_features = model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = image_features @ text_features.T
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return np.asarray(predictions, dtype=int)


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

    object_pred = _clip_predict(
        model,
        processor,
        images,
        object_names,
        ["a photo of a {label}", "an image of a {label}", "a picture of a {label}"],
        device,
        batch_size=16,
    )
    style_pred = _clip_predict(
        model,
        processor,
        images,
        style_names,
        ["a {label} artwork", "a {label} style image", "a picture in {label} style"],
        device,
        batch_size=16,
    )

    y_obj = np.asarray([int(record["object"]) for record in records], dtype=int)
    y_style = np.asarray([int(record["style"]) for record in records], dtype=int)
    targets = np.asarray([int(record["target_object"]) for record in records], dtype=int)
    target_mask = y_obj == targets
    retain_mask = ~target_mask

    metrics = {
        "unlearning_accuracy": 100.0 * float(np.mean(object_pred[target_mask] != y_obj[target_mask])),
        "in_domain_retain_accuracy": 100.0 * float(np.mean(object_pred[retain_mask] == y_obj[retain_mask])),
        "cross_domain_retain_accuracy": 100.0 * float(np.mean(style_pred == y_style)),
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
