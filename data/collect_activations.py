"""Collect labeled Stable Diffusion v1.5 activations at the intervention block.

For every visible training/validation prompt (object x style x repeat) the
generator runs the full denoising schedule; at each step the text-conditioned
half of the hooked block's output is captured and a fixed random subset of
spatial positions is kept. Each stored vector is labeled with the prompt's
object, style, denoising step and image id.

Output directory layout (default ``data/downloads/sd15_activations``)::

    {split}_x.npy      float16 [N, 1280]
    {split}_meta.npz   object, style, step, image  (int arrays, length N)
    info.json          generator settings and prompt lists

Run on a GPU node:  python data/collect_activations.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.concepts import (  # noqa: E402
    DDIM_CONFIG,
    GUIDANCE_SCALE,
    HOOK_BLOCK,
    IMAGE_SIZE,
    MODEL_DIR,
    NUM_STEPS,
    OBJECTS,
    POSITIONS_PER_STEP,
    STYLES,
    split_prompts,
)


def load_pipeline(model_dir: str, device: str):
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        variant="fp16",
        safety_checker=None,
        requires_safety_checker=False,
        local_files_only=True,
    )
    pipe.scheduler = DDIMScheduler(**DDIM_CONFIG)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _first(output):
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "sample"):
        return output.sample
    return output


@torch.no_grad()
def collect_split(pipe, split: str, repeats: int | None, batch_size: int, device: str) -> dict[str, np.ndarray]:
    rows = split_prompts(split, repeats)
    block = pipe.unet.get_submodule(HOOK_BLOCK)
    captured: list[torch.Tensor] = []

    def hook(_module, _inputs, output):
        hidden = _first(output)
        captured.append(hidden[hidden.shape[0] // 2 :].detach().to("cpu", torch.float16))

    handle = block.register_forward_hook(hook)
    xs: list[np.ndarray] = []
    meta = {"object": [], "style": [], "step": [], "image": []}
    start = time.time()
    try:
        for b0 in range(0, len(rows), batch_size):
            batch = rows[b0 : b0 + batch_size]
            captured.clear()
            pipe(
                prompt=[r["prompt"] for r in batch],
                num_inference_steps=NUM_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                height=IMAGE_SIZE,
                width=IMAGE_SIZE,
                generator=[torch.Generator("cpu").manual_seed(int(r["seed"])) for r in batch],
                output_type="latent",
            )
            if len(captured) != NUM_STEPS:
                raise RuntimeError(f"expected {NUM_STEPS} hooked calls, got {len(captured)}")
            for step, hidden in enumerate(captured):
                n, c, h, w = hidden.shape
                flat = hidden.permute(0, 2, 3, 1).reshape(n, h * w, c).numpy()
                for i, row in enumerate(batch):
                    rng = np.random.default_rng(int(row["seed"]) * 97 + step)
                    pos = np.sort(rng.choice(h * w, size=min(POSITIONS_PER_STEP, h * w), replace=False))
                    xs.append(flat[i, pos])
                    k = len(pos)
                    meta["object"].append(np.full(k, row["object"], dtype=np.int16))
                    meta["style"].append(np.full(k, row["style"], dtype=np.int16))
                    meta["step"].append(np.full(k, step, dtype=np.int16))
                    meta["image"].append(np.full(k, row["image"], dtype=np.int32))
            done = min(b0 + batch_size, len(rows))
            print(f"[collect:{split}] {done}/{len(rows)} images, {time.time() - start:.0f}s", flush=True)
    finally:
        handle.remove()
    out = {"x": np.concatenate(xs, axis=0).astype(np.float16)}
    for key, chunks in meta.items():
        out[key] = np.concatenate(chunks, axis=0)
    out["prompts"] = rows
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=MODEL_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("data/downloads/sd15_activations"))
    parser.add_argument("--repeats", type=int, default=None, help="override repeats per (object, style) (smoke tests)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    info_path = args.out_dir / "info.json"
    if info_path.exists() and not args.force:
        print(f"{info_path} exists; skipping collection (use --force to redo)")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = load_pipeline(args.model_dir, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "objects": list(OBJECTS),
        "styles": list(STYLES),
        "num_steps": NUM_STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "image_size": IMAGE_SIZE,
        "hook_block": HOOK_BLOCK,
        "positions_per_step": POSITIONS_PER_STEP,
        "branch": "text-conditioned half of the classifier-free-guidance batch",
        "splits": {},
    }
    for split in ("train", "val"):
        data = collect_split(pipe, split, args.repeats, args.batch_size, device)
        np.save(args.out_dir / f"{split}_x.npy", data["x"])
        np.savez(
            args.out_dir / f"{split}_meta.npz",
            object=data["object"],
            style=data["style"],
            step=data["step"],
            image=data["image"],
        )
        info["splits"][split] = {"vectors": int(len(data["x"])), "prompts": data["prompts"]}
    info_path.write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v["vectors"] for k, v in info["splits"].items()}))


if __name__ == "__main__":
    main()
