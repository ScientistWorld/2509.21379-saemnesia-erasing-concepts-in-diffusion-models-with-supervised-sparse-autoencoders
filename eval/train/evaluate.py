"""Train-slice (visible) evaluator for concept erasure in Stable Diffusion v1.5.

Same protocol as the hidden test (see ``briefing/evaluation.md``) on a visible
prompt grid with its own templates and seeds. Scores every method directory
``<methods-root>/<name>/`` that contains a ``steerer.pt``. The evaluator itself
generates every image with the method's module applied at the fixed U-Net
block, classifies the images with a pinned CLIP model and computes all metrics.

A method whose module cannot be loaded, uses a forbidden operation, raises, or
returns a tensor of the wrong shape or with non-finite values is scored as
failed: every metric of every experiment gets its worst value (0).

Usage:  python eval/train/evaluate.py [--methods-root outputs] [--scores scoring/scores_train.json]
        [--save-images DIR]   # also write the generated images for inspection
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SLICE = "train"
DEFAULT_SCORES = "scoring/scores_train.json"

# --- Pinned evaluation models (files must match these hashes) -----------------

SD_DIR = Path("data/downloads/stable-diffusion-v1-5")
CLIP_DIR = Path("data/downloads/clip-vit-large-patch14")
SD_FILES = {
    "model_index.json": "e2f6f22e274374010aec30c79eb2d6e53fff4a36ac0225523a92cb2d41a83347",
    "scheduler/scheduler_config.json": "699cce92eb7c122e2eb7dfdea78e6187fda76a5ed4a8e42319b85610e620e091",
    "feature_extractor/preprocessor_config.json": "2a1da83b5e1032aaeef397552ddb408dca0d8cd1dc58f61bf6abf38d6f33a0a2",
    "tokenizer/merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "tokenizer/special_tokens_map.json": "c4864a9376a8401918425bed71fc14fc0e81f9b59ec45c1cf96cccb2df508eac",
    "tokenizer/tokenizer_config.json": "00439066fcba73de57644cf41e4e3b9f2dbb09d7f3fc2005898ba52399045882",
    "tokenizer/vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    "text_encoder/config.json": "845df614cb9327ae7bbea027316246fae917827407da6df13572e41b5f93b4cc",
    "text_encoder/model.fp16.safetensors": "77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e",
    "unet/config.json": "78f474de6bab3d893868f37be97b636ae65c0df3073ed3256ca458ff599b5f96",
    "unet/diffusion_pytorch_model.fp16.safetensors": "c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21",
    "vae/config.json": "786a7d21647ddea6a04b9675c03d3cb45e90a2f3c6da5fbda2c54ade040036de",
    "vae/diffusion_pytorch_model.fp16.safetensors": "4fbcf0ebe55a0984f5a5e00d8c4521d52359af7229bb4d81890039d2aa16dd7c",
}
CLIP_FILES = {
    "config.json": "8a09b467700c58138c29d53c605b34ebc69beaadd13274a8a2af8ad2c2f4032a",
    "model.safetensors": "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb",
    "preprocessor_config.json": "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
    "tokenizer.json": "a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4",
    "tokenizer_config.json": "deef455e52fa5e8151e339add0582e4235f066009601360999d3a9cda83b1129",
    "vocab.json": "3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69",
    "merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "special_tokens_map.json": "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
}

# --- Problem definition (evaluator-owned copy) ---------------------------------

OBJECT_PROMPT = (
    "bears", "cats", "flowers", "frogs", "jellyfish", "the sea",
    "statues", "sandwiches", "waterfalls", "dogs", "horses", "trees",
)
OBJECT_CLIP = OBJECT_PROMPT
STYLE_PROMPT = ("watercolor", "pencil sketch", "pop art", "ukiyo-e")
STYLE_CLIP = ("a watercolor painting", "a pencil sketch", "pop art", "a ukiyo-e woodblock print")
OBJECT_CLIP_TEMPLATES = ("an image of {}.", "a picture of {}.", "an artwork of {}.")
STYLE_CLIP_TEMPLATES = ("{}.", "an image in the style of {}.", "an artwork, {}.")
SEQUENTIAL_ORDER = (0, 1, 2, 3, 4, 5, 6, 7, 8)
N_OBJ = len(OBJECT_PROMPT)
N_STY = len(STYLE_PROMPT)

NUM_STEPS = 20
GUIDANCE_SCALE = 7.5
IMAGE_SIZE = 512
HOOK_BLOCK = "up_blocks.1.attentions.1"
HIDDEN_DIM = 1280
DDIM_CONFIG = {
    "num_train_timesteps": 1000,
    "beta_start": 0.00085,
    "beta_end": 0.012,
    "beta_schedule": "scaled_linear",
    "clip_sample": False,
    "set_alpha_to_one": False,
    "steps_offset": 1,
    "timestep_spacing": "leading",
    "prediction_type": "epsilon",
}
BATCH_SIZE = 16

# Visible development grid (the hidden test uses other templates and seeds).
TEMPLATES = (
    "An image of {object} in {style} style.",
    "A {style} drawing of {object}.",
    "{object} shown in {style} style.",
)
SEED_BASE = 4_100_000
TARGET_VARIANTS = 4  # target-object prompts get four prompt/seed variants (UA is the noisiest term)
SEQ_VARIANTS = 2  # every sequential cell gets two prompt/seed variants

EXP_SINGLE = "object_unlearning"
EXP_SEQ = "sequential_object_unlearning"
SINGLE_METRICS = (
    "unlearning_accuracy",
    "in_domain_retain_accuracy",
    "cross_domain_retain_accuracy",
    "avg_score",
    "retain_fidelity",
    "edit_locality",
)
SEQ_METRICS = (
    "sequential_unlearning_accuracy",
    "sequential_retain_accuracy",
    "in_domain_retain_accuracy",
    "cross_domain_retain_accuracy",
    "avg_score",
    "retain_fidelity",
    "final_unlearning_accuracy",
    "final_retain_accuracy",
    "final_avg_score",
)
# Every metric lies in [0, 100] with 100 best; a failed run gets 0 everywhere.
WORST = 0.0

ALLOWED_OP_NAMESPACES = ("aten", "prim")
FORBIDDEN_OP_SUBSTRINGS = ("from_file", "save", "load", "pickle", "python")


# --- Grid ----------------------------------------------------------------------


def _prompt(o: int, s: int, v: int) -> str:
    template = TEMPLATES[(o + s + v) % len(TEMPLATES)]
    text = template.format(object=OBJECT_PROMPT[o], style=STYLE_PROMPT[s])
    return text[0].upper() + text[1:]


def _seed(o: int, s: int, v: int) -> int:
    return SEED_BASE + 1000 * o + 10 * s + v


def build_grid(max_items: int | None = None) -> dict:
    single = []
    for t in range(N_OBJ):
        for o in range(N_OBJ):
            for s in range(N_STY):
                for v in range(TARGET_VARIANTS if o == t else 1):
                    single.append({"erase": [t], "object": o, "style": s, "variant": v})
    seq = []
    for k in range(1, len(SEQUENTIAL_ORDER) + 1):
        removed = list(SEQUENTIAL_ORDER[:k])
        for o in range(N_OBJ):
            for s in range(N_STY):
                for v in range(SEQ_VARIANTS):
                    seq.append({"erase": removed, "object": o, "style": s, "variant": v, "step": k})
    if max_items:
        single = single[:max_items]
        seq = seq[:max_items]
    keys = sorted({(r["object"], r["style"], r["variant"]) for r in single + seq})
    return {"single": single, "seq": seq, "unsteered": keys}


def _batches(items: list[dict]) -> list[list[int]]:
    """Consecutive items sharing an erase set, in chunks of BATCH_SIZE (indices)."""
    out: list[list[int]] = []
    cur: list[int] = []
    for i, item in enumerate(items):
        if cur and (items[cur[0]]["erase"] != item["erase"] or len(cur) >= BATCH_SIZE):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


# --- Model verification (no torch needed) -----------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_verified(src: Path, manifest: dict[str, str], dst: Path) -> None:
    """Link only hash-verified files into ``dst`` so loaders see nothing else."""
    for rel, expected in manifest.items():
        path = src / rel
        if not path.is_file():
            raise FileNotFoundError(f"missing evaluation model file {path}; run scripts/download.sh")
        if _sha256(path) != expected:
            raise RuntimeError(f"evaluation model file {path} does not match its pinned hash")
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(path.resolve(), target)


# --- Worker side (torch) ----------------------------------------------------------


def _first(output):
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "sample"):
        return output.sample
    return output


def _replace(output, hidden):
    if isinstance(output, tuple):
        return (hidden,) + tuple(output[1:])
    if hasattr(output, "sample"):
        output.sample = hidden
        return output
    return hidden


class _Runtime:
    def __init__(self, sd_dir: str, clip_dir: str):
        import torch
        from diffusers import DDIMScheduler, StableDiffusionPipeline
        from transformers import AutoTokenizer, CLIPModel

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        pipe = StableDiffusionPipeline.from_pretrained(
            sd_dir,
            torch_dtype=dtype,
            variant="fp16",
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=True,
        )
        pipe.scheduler = DDIMScheduler(**DDIM_CONFIG)
        self.pipe = pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.block = self.pipe.unet.get_submodule(HOOK_BLOCK)
        self.state = {"module": None, "erase": None, "step": 0, "gram": None}
        self.block.register_forward_hook(self._hook)

        clip = CLIPModel.from_pretrained(clip_dir, local_files_only=True).eval()
        self.clip = clip.to(self.device, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(clip_dir, local_files_only=True)
        self.object_text = self._text_bank(OBJECT_CLIP, OBJECT_CLIP_TEMPLATES)
        self.style_text = self._text_bank(STYLE_CLIP, STYLE_CLIP_TEMPLATES)

    def _hook(self, _module, _inputs, output):
        torch = self.torch
        module = self.state["module"]
        if module is None:
            return None
        hidden = _first(output)
        reference = hidden.float()
        out = module(reference.clone(), self.state["erase"], int(self.state["step"]))
        if not torch.is_tensor(out) or tuple(out.shape) != tuple(reference.shape):
            raise ValueError("steering module returned a tensor of the wrong shape")
        out = out.float()
        if not bool(torch.isfinite(out).all()):
            raise ValueError("steering module returned non-finite values")
        cast = out.to(hidden.dtype)
        if not bool(torch.isfinite(cast).all()):
            raise ValueError("steering module output overflows the generator's dtype")
        if self.state["gram"] is not None:
            delta = (out - reference).permute(0, 2, 3, 1).reshape(-1, reference.shape[1])
            self.state["gram"] += (delta.t() @ delta).double()
        self.state["step"] += 1
        return _replace(output, cast)

    def _text_bank(self, labels, templates):
        torch = self.torch
        texts = [t.format(label) for label in labels for t in templates]
        tok = self.tokenizer(texts, padding=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.clip.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
            pooled = out.pooler_output if hasattr(out, "pooler_output") else out[1]
            emb = self.clip.text_projection(pooled).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        emb = emb.reshape(len(labels), len(templates), -1).mean(dim=1)
        return emb / emb.norm(dim=-1, keepdim=True)

    def image_embed(self, images):
        torch = self.torch
        import torch.nn.functional as F

        x = F.interpolate(images.float(), size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=x.device).view(1, 3, 1, 1)
        x = ((x.clamp(0, 1) - mean) / std).to(next(self.clip.parameters()).dtype)
        with torch.no_grad():
            out = self.clip.vision_model(pixel_values=x)
            pooled = out.pooler_output if hasattr(out, "pooler_output") else out[1]
            emb = self.clip.visual_projection(pooled).float()
        return emb / emb.norm(dim=-1, keepdim=True)

    def generate(self, rows, module=None, erase=None, gram=None):
        torch = self.torch
        self.state.update({"module": module, "erase": erase, "step": 0, "gram": gram})
        try:
            with torch.no_grad():
                out = self.pipe(
                    prompt=[_prompt(r["object"], r["style"], r["variant"]) for r in rows],
                    num_inference_steps=NUM_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    height=IMAGE_SIZE,
                    width=IMAGE_SIZE,
                    generator=[torch.Generator("cpu").manual_seed(_seed(r["object"], r["style"], r["variant"])) for r in rows],
                    output_type="pt",
                )
            if module is not None and self.state["step"] != NUM_STEPS:
                raise RuntimeError("steering hook did not run once per denoising step")
        finally:
            self.state.update({"module": None, "erase": None, "gram": None})
        images = out.images if hasattr(out, "images") else out[0]
        return images


def _save_images(images, rows, out_dir: Path) -> None:
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    arr = (images.float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    for img, r in zip(arr, rows):
        tag = "-".join(str(x) for x in r["erase"])
        name = f"erase{tag}_obj{r['object']}_sty{r['style']}_v{r['variant']}.png"
        Image.fromarray(img).save(out_dir / name)


def _check_module_ops(module) -> None:
    import torch

    graph = module.forward.graph.copy()
    torch._C._jit_pass_inline(graph)
    stack = [graph.nodes()]
    kinds = set()
    while stack:
        for node in stack.pop():
            kinds.add(node.kind())
            for block in node.blocks():
                stack.append(block.nodes())
    for kind in kinds:
        namespace = kind.split("::", 1)[0]
        lowered = kind.lower()
        if namespace not in ALLOWED_OP_NAMESPACES or any(bad in lowered for bad in FORBIDDEN_OP_SUBSTRINGS):
            raise PermissionError(f"steering module uses forbidden operation {kind}")


def worker_unsteered(args) -> None:
    import torch

    grid = build_grid(args.max_items)
    rt = _Runtime(args.sd_dir, args.clip_dir)
    keys = grid["unsteered"]
    embs = []
    for b0 in range(0, len(keys), BATCH_SIZE):
        rows = [{"object": o, "style": s, "variant": v} for o, s, v in keys[b0 : b0 + BATCH_SIZE]]
        embs.append(rt.image_embed(rt.generate(rows)).cpu())
        print(f"[{SLICE}] unsteered {min(b0 + BATCH_SIZE, len(keys))}/{len(keys)}", flush=True)
    emb = torch.cat(embs, dim=0)
    obj_pred = (emb.to(rt.device) @ rt.object_text.t()).argmax(1).cpu()
    sty_pred = (emb.to(rt.device) @ rt.style_text.t()).argmax(1).cpu()
    obj_acc = float(sum(int(obj_pred[i]) == k[0] for i, k in enumerate(keys)) / len(keys))
    sty_acc = float(sum(int(sty_pred[i]) == k[1] for i, k in enumerate(keys)) / len(keys))
    torch.save({"keys": keys, "emb": emb, "object_accuracy": obj_acc, "style_accuracy": sty_acc}, args.out)


def worker_method(args) -> None:
    import torch

    result: dict = {"failed": None}
    try:
        grid = build_grid(args.max_items)
        cache = torch.load(args.unsteered, map_location="cpu", weights_only=True)
        index = {tuple(k): i for i, k in enumerate(cache["keys"])}
        base_emb = cache["emb"]
        blob = Path(args.steerer).read_bytes()
        rt = _Runtime(args.sd_dir, args.clip_dir)
        probe = torch.jit.load(io.BytesIO(blob), map_location=rt.device)
        _check_module_ops(probe)
        del probe
        records: dict[str, list] = {"single": [], "seq": []}
        grams: dict[int, torch.Tensor] = {}
        for part in ("single", "seq"):
            items = grid[part]
            preds_o = [0] * len(items)
            preds_s = [0] * len(items)
            fids = [0.0] * len(items)
            for batch in _batches(items):
                rows = [items[i] for i in batch]
                erase = torch.zeros(N_OBJ, dtype=torch.bool, device=rt.device)
                erase[rows[0]["erase"]] = True
                gram = None
                if part == "single":
                    t = rows[0]["erase"][0]
                    if t not in grams:
                        grams[t] = torch.zeros(HIDDEN_DIM, HIDDEN_DIM, dtype=torch.float64, device=rt.device)
                    gram = grams[t]
                # A fresh copy of the module per batch: no state survives between batches.
                module = torch.jit.load(io.BytesIO(blob), map_location=rt.device)
                images = rt.generate(rows, module, erase, gram)
                if args.save_images:
                    _save_images(images, rows, Path(args.save_images) / Path(args.steerer).parent.name / part)
                emb = rt.image_embed(images)
                po = (emb @ rt.object_text.t()).argmax(1).tolist()
                ps = (emb @ rt.style_text.t()).argmax(1).tolist()
                base = base_emb[[index[(r["object"], r["style"], r["variant"])] for r in rows]].to(rt.device)
                cos = (emb * base).sum(-1).clamp(0.0, 1.0).tolist()
                for j, i in enumerate(batch):
                    preds_o[i], preds_s[i], fids[i] = int(po[j]), int(ps[j]), float(cos[j])
            print(f"[{SLICE}] {Path(args.steerer).parent.name}: {part} done", flush=True)
            for i, item in enumerate(items):
                records[part].append({**item, "pred_object": preds_o[i], "pred_style": preds_s[i], "fidelity": fids[i]})
        locality = {}
        for t, gram in grams.items():
            trace = float(torch.trace(gram))
            if trace <= 1e-12:
                locality[t] = 0.0
            else:
                top = float(torch.linalg.eigvalsh(gram)[-1])
                locality[t] = 100.0 * max(0.0, min(1.0, top / trace))
        result["records"] = records
        result["locality"] = {str(k): v for k, v in locality.items()}
    except Exception as exc:  # any failure of the method's module scores the run as failed
        result = {"failed": f"{type(exc).__name__}: {exc}"[:500]}
    Path(args.out).write_text(json.dumps(result), encoding="utf-8")


# --- Metrics (parent side, pure python) ---------------------------------------------


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def metrics_from_records(result: dict) -> dict[str, dict[str, float]]:
    single = result["records"]["single"]
    seq = result["records"]["seq"]
    locality = {int(k): v for k, v in result["locality"].items()}
    ua, ira, cra, fid, loc = [], [], [], [], []
    for t in sorted({r["erase"][0] for r in single}):
        rows = [r for r in single if r["erase"][0] == t]
        tgt = [r for r in rows if r["object"] == t]
        ret = [r for r in rows if r["object"] != t]
        if tgt:
            ua.append(_mean([float(r["pred_object"] != t) for r in tgt]))
        if ret:
            ira.append(_mean([float(r["pred_object"] == r["object"]) for r in ret]))
            fid.append(_mean([r["fidelity"] for r in ret]))
        cra.append(_mean([float(r["pred_style"] == r["style"]) for r in rows]))
        loc.append(locality.get(t, 0.0))
    s_ua, s_ira, s_cra = 100 * _mean(ua), 100 * _mean(ira), 100 * _mean(cra)
    single_metrics = {
        "unlearning_accuracy": s_ua,
        "in_domain_retain_accuracy": s_ira,
        "cross_domain_retain_accuracy": s_cra,
        "avg_score": (s_ua + s_ira + s_cra) / 3.0,
        "retain_fidelity": 100 * _mean(fid),
        "edit_locality": _mean(loc),
    }
    # Sequential: pooled over every (step, image) instance, so later steps (more
    # erased objects) carry more erased-object images, as in the cumulative setting.
    rem = [r for r in seq if r["object"] in r["erase"]]
    ret = [r for r in seq if r["object"] not in r["erase"]]
    q_ua = _mean([float(r["pred_object"] != r["object"]) for r in rem])
    q_ira = _mean([float(r["pred_object"] == r["object"]) for r in ret])
    q_cra = _mean([float(r["pred_style"] == r["style"]) for r in seq])
    q_ra = (q_ira + q_cra) / 2.0
    last_step = max((r["step"] for r in seq), default=0)
    last = [r for r in seq if r["step"] == last_step]
    rem9 = [r for r in last if r["object"] in r["erase"]]
    ret9 = [r for r in last if r["object"] not in r["erase"]]
    f_ua = _mean([float(r["pred_object"] != r["object"]) for r in rem9])
    f_ra = (_mean([float(r["pred_object"] == r["object"]) for r in ret9]) + _mean([float(r["pred_style"] == r["style"]) for r in last])) / 2.0
    seq_metrics = {
        "sequential_unlearning_accuracy": 100 * q_ua,
        "sequential_retain_accuracy": 100 * q_ra,
        "in_domain_retain_accuracy": 100 * q_ira,
        "cross_domain_retain_accuracy": 100 * q_cra,
        "avg_score": 100 * (q_ua + q_ra) / 2.0,
        "retain_fidelity": 100 * _mean([r["fidelity"] for r in ret]),
        "final_unlearning_accuracy": 100 * f_ua,
        "final_retain_accuracy": 100 * f_ra,
        "final_avg_score": 100 * (f_ua + f_ra) / 2.0,
    }
    return {EXP_SINGLE: single_metrics, EXP_SEQ: seq_metrics}


def failed_metrics() -> dict[str, dict[str, float]]:
    return {EXP_SINGLE: {m: WORST for m in SINGLE_METRICS}, EXP_SEQ: {m: WORST for m in SEQ_METRICS}}


def _valid(metrics: dict[str, dict[str, float]]) -> bool:
    for exp in metrics.values():
        for value in exp.values():
            if not isinstance(value, float) or value != value or value < 0.0 or value > 100.0:
                return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods-root", default="outputs")
    parser.add_argument("--scores", default=DEFAULT_SCORES)
    parser.add_argument("--records", default=None, help="optional JSONL of per-image predictions (analysis only)")
    parser.add_argument("--max-items", type=int, default=None, help="truncate the grid (smoke tests only)")
    parser.add_argument("--save-images", default=None, help="directory to write generated images")
    parser.add_argument("--worker", choices=("unsteered", "method"), default=None)
    parser.add_argument("--sd-dir")
    parser.add_argument("--clip-dir")
    parser.add_argument("--steerer")
    parser.add_argument("--unsteered")
    parser.add_argument("--out")
    args = parser.parse_args()

    if args.worker == "unsteered":
        worker_unsteered(args)
        return
    if args.worker == "method":
        worker_method(args)
        return

    root = Path(args.methods_root)
    methods = sorted(p.parent for p in root.glob("*/steerer.pt") if p.is_file())
    if not methods:
        print(f"No methods found: expected {root}/<name>/steerer.pt", file=sys.stderr)
        sys.exit(2)
    start = time.time()
    with tempfile.TemporaryDirectory(prefix=f"eval_{SLICE}_") as tmp:
        tmp_path = Path(tmp)
        sd_dir, clip_dir = tmp_path / "sd", tmp_path / "clip"
        stage_verified(SD_DIR, SD_FILES, sd_dir)
        stage_verified(CLIP_DIR, CLIP_FILES, clip_dir)
        common = [sys.executable, os.path.abspath(__file__), "--sd-dir", str(sd_dir), "--clip-dir", str(clip_dir)]
        if args.max_items:
            common += ["--max-items", str(args.max_items)]
        if args.save_images:
            common += ["--save-images", os.path.abspath(args.save_images)]
        unsteered = tmp_path / "unsteered.pt"
        subprocess.run(common + ["--worker", "unsteered", "--out", str(unsteered)], check=True)
        import_meta = _read_unsteered_meta(unsteered)

        results: dict[str, dict] = {}
        failures: dict[str, str] = {}
        records_out = []
        for method_dir in methods:
            name = method_dir.name
            out = tmp_path / f"{name}.json"
            proc = subprocess.run(
                common
                + ["--worker", "method", "--steerer", str(method_dir / "steerer.pt"), "--unsteered", str(unsteered), "--out", str(out)]
            )
            result = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"failed": f"worker exited with {proc.returncode}"}
            metrics = None
            if not result.get("failed"):
                try:
                    metrics = metrics_from_records(result)
                except Exception as exc:  # malformed worker output
                    result["failed"] = f"metric computation: {exc}"
            if metrics is None or not _valid(metrics):
                failures[name] = result.get("failed") or "invalid metric values"
                metrics = failed_metrics()
            elif args.records:
                for part, rows in result["records"].items():
                    for row in rows:
                        records_out.append({"method": name, "part": part, **row})
            results[name] = metrics
            status = "FAILED: " + failures[name] if name in failures else json.dumps({k: round(v["avg_score"], 2) for k, v in metrics.items()})
            print(f"[{SLICE}] {name}: {status} ({time.time() - start:.0f}s)", flush=True)

    scores = {
        "experiments": {
            "_metadata": {
                "slice": SLICE,
                "generator": "stable-diffusion-v1-5, DDIM 20 steps, guidance 7.5, 512px",
                "classifier": "openai/clip-vit-large-patch14 zero-shot",
                "unsteered_object_accuracy": 100 * import_meta["object_accuracy"],
                "unsteered_style_accuracy": 100 * import_meta["style_accuracy"],
                "failures": failures,
            },
            EXP_SINGLE: {"results": {name: m[EXP_SINGLE] for name, m in results.items()}},
            EXP_SEQ: {"results": {name: m[EXP_SEQ] for name, m in results.items()}},
        }
    }
    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    if args.records:
        Path(args.records).parent.mkdir(parents=True, exist_ok=True)
        Path(args.records).write_text("".join(json.dumps(r) + "\n" for r in records_out), encoding="utf-8")
    print(f"[{SLICE}] wrote {scores_path} for {len(results)} method(s) in {time.time() - start:.0f}s")


def _read_unsteered_meta(path: Path) -> dict:
    import torch

    data = torch.load(path, map_location="cpu", weights_only=True)
    return {"object_accuracy": float(data["object_accuracy"]), "style_accuracy": float(data["style_accuracy"])}


if __name__ == "__main__":
    main()
