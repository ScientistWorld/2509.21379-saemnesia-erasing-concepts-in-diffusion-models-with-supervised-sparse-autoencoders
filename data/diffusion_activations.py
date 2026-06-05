from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionPipeline


OBJECTS = ("cat", "dog", "flower", "waterfall")
STYLES = ("sketch", "oil painting")
TEMPLATES = (
    "a {style} image of a {object}",
    "a detailed {style} depiction of a {object}",
    "a centered {object} rendered as {style}",
    "a close-up {style} picture of a {object}",
)


def _pick_cross_attention_module(unet: torch.nn.Module, target_module: str) -> tuple[str, torch.nn.Module]:
    candidates = [(name, module) for name, module in unet.named_modules() if name.endswith("attn2")]
    if not candidates:
        candidates = [(name, module) for name, module in unet.named_modules() if "attn2" in name]
    if not candidates:
        raise RuntimeError("No U-Net cross-attention module containing 'attn2' was found.")
    if target_module:
        for name, module in candidates:
            if target_module in name:
                return name, module
    for name, module in candidates:
        if "up_blocks.1.attentions.1" in name:
            return name, module
    for name, module in candidates:
        if "up_blocks.1" in name:
            return name, module
    return candidates[0]


def _flatten_activation(output: object) -> torch.Tensor:
    if isinstance(output, tuple):
        output = output[0]
    if not torch.is_tensor(output):
        raise TypeError(f"Expected tensor attention output, got {type(output)!r}")
    hidden = output.detach().float()
    if hidden.ndim == 4:
        hidden = hidden.permute(0, 2, 3, 1).reshape(hidden.shape[0], -1, hidden.shape[1])
    elif hidden.ndim == 3:
        pass
    elif hidden.ndim == 2:
        hidden = hidden[:, None, :]
    else:
        raise ValueError(f"Unsupported activation shape: {tuple(hidden.shape)}")

    # Classifier-free guidance evaluates unconditional and conditional batches
    # together. The conditional half is the prompt-conditioned activation.
    if hidden.shape[0] > 1 and hidden.shape[0] % 2 == 0:
        hidden = hidden[hidden.shape[0] // 2 :]
    return hidden.reshape(-1, hidden.shape[-1]).cpu()


def _prompt(split: str, obj: str, style: str, repeat: int) -> str:
    template = TEMPLATES[(repeat + len(split)) % len(TEMPLATES)]
    return template.format(object=obj, style=style)


def _sample_rows(x: torch.Tensor, max_rows: int) -> np.ndarray:
    if x.shape[0] <= max_rows:
        return x.numpy().astype(np.float32)
    indices = torch.linspace(0, x.shape[0] - 1, steps=max_rows).long()
    return x[indices].numpy().astype(np.float32)


@torch.no_grad()
def collect(args: argparse.Namespace) -> dict[str, np.ndarray | str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model_dir,
        torch_dtype=dtype,
        local_files_only=True,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    hook_name, hook_module = _pick_cross_attention_module(pipe.unet, args.target_module)

    captured: list[torch.Tensor] = []

    def hook(_module: torch.nn.Module, _inputs: tuple[object, ...], output: object) -> None:
        captured.append(_flatten_activation(output))

    handle = hook_module.register_forward_hook(hook)
    split_repeats = {
        "train": args.train_repeats,
        "val": args.val_repeats,
        "test": args.test_repeats,
    }
    arrays: dict[str, list[np.ndarray]] = {f"{split}_x": [] for split in split_repeats}
    labels: dict[str, list[np.ndarray]] = {}
    for split in split_repeats:
        labels[f"{split}_object"] = []
        labels[f"{split}_style"] = []
        labels[f"{split}_prompt_id"] = []

    try:
        for split, repeats in split_repeats.items():
            prompt_id = 0
            for obj_id, obj in enumerate(OBJECTS):
                for style_id, style in enumerate(STYLES):
                    for repeat in range(repeats):
                        captured.clear()
                        prompt = _prompt(split, obj, style, repeat)
                        seed = args.seed + 10_000 * list(split_repeats).index(split) + 100 * obj_id + 10 * style_id + repeat
                        generator = torch.Generator(device=device).manual_seed(seed)
                        pipe(
                            prompt,
                            num_inference_steps=args.num_inference_steps,
                            guidance_scale=args.guidance_scale,
                            height=args.height,
                            width=args.width,
                            generator=generator,
                            output_type="latent",
                        )
                        if not captured:
                            raise RuntimeError(f"No activations captured for prompt: {prompt}")
                        prompt_x = _sample_rows(torch.cat(captured, dim=0), args.max_vectors_per_prompt)
                        arrays[f"{split}_x"].append(prompt_x)
                        labels[f"{split}_object"].append(np.full(len(prompt_x), obj_id, dtype=np.int64))
                        labels[f"{split}_style"].append(np.full(len(prompt_x), style_id, dtype=np.int64))
                        labels[f"{split}_prompt_id"].append(np.full(len(prompt_x), prompt_id, dtype=np.int64))
                        prompt_id += 1
    finally:
        handle.remove()

    result: dict[str, np.ndarray | str] = {
        "objects": np.asarray(OBJECTS),
        "styles": np.asarray(STYLES),
        "activation_source": np.asarray(str(args.model_dir)),
        "hook_module": np.asarray(hook_name),
        "num_inference_steps": np.asarray(args.num_inference_steps, dtype=np.int64),
    }
    for key, chunks in arrays.items():
        result[key] = np.concatenate(chunks, axis=0)
    for key, chunks in labels.items():
        result[key] = np.concatenate(chunks, axis=0)

    train_x = result["train_x"]
    train_object = result["train_object"]
    train_style = result["train_style"]
    assert isinstance(train_x, np.ndarray)
    assert isinstance(train_object, np.ndarray)
    assert isinstance(train_style, np.ndarray)
    result["object_proto"] = np.stack([train_x[train_object == i].mean(axis=0) for i in range(len(OBJECTS))])
    result["style_proto"] = np.stack([train_x[train_style == i].mean(axis=0) for i in range(len(STYLES))])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("data/downloads/tiny-stable-diffusion-torch"))
    parser.add_argument("--out", type=Path, default=Path("data/downloads/saemnesia_diffusion_activations.npz"))
    parser.add_argument("--num-inference-steps", type=int, default=6)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--max-vectors-per-prompt", type=int, default=128)
    parser.add_argument("--target-module", default="up_blocks.1.attentions.1")
    parser.add_argument("--train-repeats", type=int, default=4)
    parser.add_argument("--val-repeats", type=int, default=2)
    parser.add_argument("--test-repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()
    if not (args.model_dir / "model_index.json").exists():
        raise FileNotFoundError(f"Missing local model at {args.model_dir}. Run scripts/download.sh first.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = collect(args)
    np.savez_compressed(args.out, **data)
    summary = {key: list(value.shape) if isinstance(value, np.ndarray) else str(value) for key, value in data.items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
