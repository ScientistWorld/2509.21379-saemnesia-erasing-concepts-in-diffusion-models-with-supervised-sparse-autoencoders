"""Generate the gym's image grid (same prompts, seeds, steps, size and metadata as
method/diffusion_generate.py) with NO intervention in the denoising pass."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

sys.path.insert(0, "/home/user/method")
from diffusion_generate import TEMPLATES, _pick_cross_attention_module  # noqa: E402

OBJECTS = ["cat", "dog", "flower", "waterfall"]
STYLES = ["sketch", "oil painting"]


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=Path("data/downloads/tiny-stable-diffusion-torch"))
    p.add_argument("--seed", type=int, default=909)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(a.model_dir, torch_dtype=dtype, local_files_only=True,
                                                   safety_checker=None, requires_safety_checker=False).to(device)
    pipe.set_progress_bar_config(disable=True)
    hook_name, _ = _pick_cross_attention_module(pipe.unet, "up_blocks.1.attentions.1")
    records = []
    for target, target_name in enumerate(OBJECTS):
        for obj_id, obj in enumerate(OBJECTS):
            for style_id, style in enumerate(STYLES):
                prompt = TEMPLATES[(target + obj_id + style_id) % len(TEMPLATES)].format(object=obj, style=style)
                g = torch.Generator(device=device).manual_seed(a.seed + 10_000 * target + 100 * obj_id + style_id)
                image = pipe(prompt, num_inference_steps=6, guidance_scale=7.5, height=64, width=64, generator=g).images[0]
                rel = Path("images") / f"target_{target_name}" / f"{obj}_{style}.png"
                (a.out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                image.save(a.out_dir / rel)
                records.append({"image": str(rel), "prompt": prompt, "target_object": target,
                                "target_object_name": target_name, "object": obj_id, "object_name": obj,
                                "style": style_id, "style_name": style, "hook_module": hook_name})
    (a.out_dir / "images.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
