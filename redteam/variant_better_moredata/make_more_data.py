"""Build 3x-larger TRAINING sets for both benchmarks (val/test/prototypes unchanged).

Diffusion: extra train prompts are generated with the gym's own extractor
(data/diffusion_activations.py helpers, same hooked block, same steps / vector
count as the stored benchmark file) using fresh noise seeds; they are appended
to the stored train split. Val, test and the evaluator prototypes are copied
from the stored file unchanged, so the hidden test is untouched.

Synthetic: the generator's seed-7 prototypes/mixing are rebuilt exactly and
extra train samples are drawn from the same distribution with a new RNG.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user/data")


def more_diffusion(src: Path, out: Path, extra_repeats: int, model_dir: Path) -> None:
    import torch
    from diffusers import StableDiffusionPipeline
    import diffusion_activations as da

    base = dict(np.load(src, allow_pickle=True))
    steps = int(base["num_inference_steps"])
    max_rows = base["train_x"].shape[0] // (len(da.OBJECTS) * len(da.STYLES) * 4)  # 4 stored train repeats
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=dtype, local_files_only=True,
                                                   safety_checker=None, requires_safety_checker=False).to(device)
    pipe.set_progress_bar_config(disable=True)
    name, module = da._pick_cross_attention_module(pipe.unet, "up_blocks.1.attentions.1")
    assert name == str(base["hook_module"]), (name, base["hook_module"])
    captured: list = []
    handle = module.register_forward_hook(lambda _m, _i, o: captured.append(da._flatten_activation(o)))
    xs, objs, styles, pids = [], [], [], []
    next_pid = int(base["train_prompt_id"].max()) + 1
    try:
        for obj_id, obj in enumerate(da.OBJECTS):
            for style_id, style in enumerate(da.STYLES):
                for repeat in range(extra_repeats):
                    captured.clear()
                    prompt = da._prompt("train", obj, style, repeat)
                    seed = 777_000 + 1000 * obj_id + 100 * style_id + repeat  # disjoint from the gym's seeds
                    g = torch.Generator(device=device).manual_seed(seed)
                    pipe(prompt, num_inference_steps=steps, guidance_scale=7.5, height=64, width=64,
                         generator=g, output_type="latent")
                    rows = da._sample_rows(torch.cat(captured, dim=0), max_rows)
                    xs.append(rows)
                    objs.append(np.full(len(rows), obj_id, dtype=np.int64))
                    styles.append(np.full(len(rows), style_id, dtype=np.int64))
                    pids.append(np.full(len(rows), next_pid, dtype=np.int64))
                    next_pid += 1
    finally:
        handle.remove()
    merged = dict(base)
    merged["train_x"] = np.concatenate([base["train_x"]] + xs).astype(np.float32)
    merged["train_object"] = np.concatenate([base["train_object"]] + objs)
    merged["train_style"] = np.concatenate([base["train_style"]] + styles)
    merged["train_prompt_id"] = np.concatenate([base["train_prompt_id"]] + pids)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **merged)
    print("diffusion train", base["train_x"].shape, "->", merged["train_x"].shape)


def more_synthetic(src: Path, out: Path, factor: int) -> None:
    import synthetic_activations as sa

    base = dict(np.load(src, allow_pickle=True))
    rng = np.random.default_rng(7)
    n_o, n_s, dim = len(sa.OBJECTS), len(sa.STYLES), 64
    basis = sa._orthogonal_matrix(rng, n_o + n_s + 10, dim)
    object_proto = basis[:n_o] * 3.0
    style_proto = basis[n_o:n_o + n_s] * 1.8
    nuisance = basis[n_o + n_s:]
    object_proto = object_proto + rng.normal(0.0, 0.35, size=(n_o, nuisance.shape[0])).astype(np.float32) @ nuisance
    style_proto = style_proto + rng.normal(0.0, 0.25, size=(n_s, nuisance.shape[0])).astype(np.float32) @ nuisance
    assert np.allclose(object_proto, base["object_proto"], atol=1e-5)
    assert np.allclose(style_proto, base["style_proto"], atol=1e-5)
    rng2 = np.random.default_rng(1007)
    per_pair = 48 * (factor - 1)
    xs, oi, si = [], [], []
    for o in range(n_o):
        for s in range(n_s):
            for _ in range(per_pair):
                x = (rng2.normal(1.0, 0.18) * object_proto[o] + rng2.normal(1.0, 0.18) * style_proto[s]
                     + 0.20 * (object_proto[o] * style_proto[s]) + rng2.normal(0.0, 0.42, size=dim))
                xs.append(x.astype(np.float32)); oi.append(o); si.append(s)
    merged = dict(base)
    merged["train_x"] = np.concatenate([base["train_x"], np.stack(xs)]).astype(np.float32)
    merged["train_object"] = np.concatenate([base["train_object"], np.asarray(oi, dtype=np.int64)])
    merged["train_style"] = np.concatenate([base["train_style"], np.asarray(si, dtype=np.int64)])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **merged)
    print("synthetic train", base["train_x"].shape, "->", merged["train_x"].shape)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--diffusion-src", type=Path, default=Path("data/downloads/saemnesia_diffusion_activations.npz"))
    p.add_argument("--synthetic-src", type=Path, default=Path("data/saemnesia_synthetic.npz"))
    p.add_argument("--out-dir", type=Path, default=Path("tmp/rt/moredata"))
    p.add_argument("--model-dir", type=Path, default=Path("data/downloads/tiny-stable-diffusion-torch"))
    a = p.parse_args()
    more_synthetic(a.synthetic_src, a.out_dir / "synthetic_3x.npz", 3)
    more_diffusion(a.diffusion_src, a.out_dir / "diffusion_3x.npz", 8, a.model_dir)


if __name__ == "__main__":
    main()
