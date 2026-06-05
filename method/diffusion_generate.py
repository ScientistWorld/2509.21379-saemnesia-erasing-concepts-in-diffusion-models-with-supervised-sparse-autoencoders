from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

from saemnesia import TopKSAE


TEMPLATES = (
    "a {style} image of a {object}",
    "a detailed {style} depiction of a {object}",
)


def _pick_cross_attention_module(unet: torch.nn.Module, target_module: str) -> tuple[str, torch.nn.Module]:
    candidates = [(name, module) for name, module in unet.named_modules() if name.endswith("attn2")]
    if not candidates:
        candidates = [(name, module) for name, module in unet.named_modules() if "attn2" in name]
    if not candidates:
        raise RuntimeError("No U-Net cross-attention module containing 'attn2' was found.")
    for name, module in candidates:
        if target_module and target_module in name:
            return name, module
    for name, module in candidates:
        if "up_blocks.1.attentions.1" in name:
            return name, module
    return candidates[0]


def _restore_output(original: object, hidden: torch.Tensor) -> object:
    if isinstance(original, tuple):
        return (hidden, *original[1:])
    return hidden


def _load_checkpoint(path: Path, device: str) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _steer_hidden(
    hidden: torch.Tensor,
    model: TopKSAE,
    checkpoint: dict,
    target: int,
    mode: str,
) -> torch.Tensor:
    if hidden.ndim == 2:
        hidden_view = hidden[:, None, :]
        squeeze = True
    elif hidden.ndim == 3:
        hidden_view = hidden
        squeeze = False
    else:
        return hidden

    edited = hidden_view.clone()
    start = edited.shape[0] // 2 if edited.shape[0] > 1 and edited.shape[0] % 2 == 0 else 0
    cond = edited[start:]
    flat = cond.reshape(-1, cond.shape[-1])
    dtype = flat.dtype
    _, _, z = model(flat.float())

    concept_means = checkpoint["concept_means"].to(z.device)
    global_means = checkpoint["global_means"].to(z.device)
    if mode == "saemnesia":
        object_map = checkpoint["object_map"]
        latent = int(object_map[target] if target in object_map else object_map[str(target)])
        gamma_lookup = checkpoint["gamma_by_concept"]
        gamma = float(gamma_lookup.get(target, gamma_lookup.get(str(target), -5.0)))
        latents = [latent]
    else:
        latents = [int(x) for x in checkpoint["top_latents"][target].tolist()]
        gamma = float(checkpoint["steering_gamma"])

    for latent in latents:
        mask = z[:, latent] > global_means[latent]
        z[mask, latent] = gamma * concept_means[target, latent] * z[mask, latent]

    decoded = model.decode(z).to(dtype=dtype).reshape_as(cond)
    edited[start:] = decoded
    return edited[:, 0, :] if squeeze else edited


@torch.no_grad()
def generate(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    checkpoint = _load_checkpoint(args.checkpoint, device)
    model = TopKSAE(int(checkpoint["dim"]), int(checkpoint["n_latents"]), int(checkpoint["k"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    objects = [str(x) for x in checkpoint["objects"]]
    styles = [str(x) for x in checkpoint["styles"]]
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model_dir,
        torch_dtype=dtype,
        local_files_only=True,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    hook_name, hook_module = _pick_cross_attention_module(pipe.unet, args.target_module)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    image_dir = args.out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    records = []

    current_target = {"value": 0}

    def hook(_module: torch.nn.Module, _inputs: tuple[object, ...], output: object) -> object:
        hidden = output[0] if isinstance(output, tuple) else output
        if torch.is_tensor(hidden):
            hidden = _steer_hidden(hidden, model, checkpoint, current_target["value"], args.mode)
        return _restore_output(output, hidden)

    handle = hook_module.register_forward_hook(hook)
    try:
        for target, target_name in enumerate(objects):
            current_target["value"] = target
            for obj_id, obj in enumerate(objects):
                for style_id, style in enumerate(styles):
                    template = TEMPLATES[(target + obj_id + style_id) % len(TEMPLATES)]
                    prompt = template.format(object=obj, style=style)
                    seed = args.seed + 10_000 * target + 100 * obj_id + style_id
                    generator = torch.Generator(device=device).manual_seed(seed)
                    image = pipe(
                        prompt,
                        num_inference_steps=args.num_inference_steps,
                        guidance_scale=args.guidance_scale,
                        height=args.height,
                        width=args.width,
                        generator=generator,
                    ).images[0]
                    rel_path = Path("images") / f"target_{target_name}" / f"{obj}_{style}.png"
                    out_path = args.out_dir / rel_path
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    image.save(out_path)
                    records.append(
                        {
                            "image": str(rel_path),
                            "prompt": prompt,
                            "target_object": target,
                            "target_object_name": target_name,
                            "object": obj_id,
                            "object_name": obj,
                            "style": style_id,
                            "style_name": style,
                            "hook_module": hook_name,
                        }
                    )
    finally:
        handle.remove()

    (args.out_dir / "images.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("saemnesia", "unsupervised"), required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("data/downloads/tiny-stable-diffusion-torch"))
    parser.add_argument("--target-module", default="up_blocks.1.attentions.1")
    parser.add_argument("--num-inference-steps", type=int, default=6)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=909)
    args = parser.parse_args()
    generate(args)


if __name__ == "__main__":
    main()
