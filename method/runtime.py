"""Stable Diffusion + CLIP runtime used by the method's own multiplier search.

This is the method's copy of the public generation/classification protocol
(the evaluator keeps its own). It generates images with a steering module
hooked at the intervention block and classifies them zero-shot with CLIP.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.concepts import (  # noqa: E402
    CLIP_DIR,
    DDIM_CONFIG,
    GUIDANCE_SCALE,
    HOOK_BLOCK,
    IMAGE_SIZE,
    MODEL_DIR,
    NUM_STEPS,
    OBJECT_PROMPT,
    STYLE_PROMPT,
)

OBJECT_CLIP = OBJECT_PROMPT
STYLE_CLIP = ("a watercolor painting", "a pencil sketch", "pop art", "a ukiyo-e woodblock print")
OBJECT_CLIP_TEMPLATES = ("an image of {}.", "a picture of {}.", "an artwork of {}.")
STYLE_CLIP_TEMPLATES = ("{}.", "an image in the style of {}.", "an artwork, {}.")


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


class Runtime:
    def __init__(self, model_dir: str = MODEL_DIR, clip_dir: str = CLIP_DIR, with_clip: bool = True) -> None:
        from diffusers import DDIMScheduler, StableDiffusionPipeline

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        pipe = StableDiffusionPipeline.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            variant="fp16",
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=True,
        )
        pipe.scheduler = DDIMScheduler(**DDIM_CONFIG)
        self.pipe = pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.state = {"module": None, "erase": None, "step": 0}
        self.pipe.unet.get_submodule(HOOK_BLOCK).register_forward_hook(self._hook)
        if with_clip:
            from transformers import AutoTokenizer, CLIPModel

            self.clip = CLIPModel.from_pretrained(clip_dir, local_files_only=True).eval().to(self.device, dtype)
            self.tokenizer = AutoTokenizer.from_pretrained(clip_dir, local_files_only=True)
            self.object_text = self._text_bank(OBJECT_CLIP, OBJECT_CLIP_TEMPLATES)
            self.style_text = self._text_bank(STYLE_CLIP, STYLE_CLIP_TEMPLATES)

    def _hook(self, _module, _inputs, output):
        module = self.state["module"]
        if module is None:
            return None
        hidden = _first(output)
        out = module(hidden.float(), self.state["erase"], int(self.state["step"]))
        self.state["step"] += 1
        return _replace(output, out.to(hidden.dtype))

    @torch.no_grad()
    def _text_bank(self, labels, templates):
        texts = [t.format(label) for label in labels for t in templates]
        tok = self.tokenizer(texts, padding=True, return_tensors="pt").to(self.device)
        out = self.clip.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
        pooled = out.pooler_output if hasattr(out, "pooler_output") else out[1]
        emb = self.clip.text_projection(pooled).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        emb = emb.reshape(len(labels), len(templates), -1).mean(dim=1)
        return emb / emb.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def image_embed(self, images: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images.float(), size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=x.device).view(1, 3, 1, 1)
        x = ((x.clamp(0, 1) - mean) / std).to(next(self.clip.parameters()).dtype)
        out = self.clip.vision_model(pixel_values=x)
        pooled = out.pooler_output if hasattr(out, "pooler_output") else out[1]
        emb = self.clip.visual_projection(pooled).float()
        return emb / emb.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def classify(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.image_embed(images)
        return (emb @ self.object_text.t()).argmax(1).cpu(), (emb @ self.style_text.t()).argmax(1).cpu()

    @torch.no_grad()
    def generate(self, prompts: list[str], seeds: list[int], module=None, erase: torch.Tensor | None = None) -> torch.Tensor:
        self.state.update({"module": module, "erase": erase, "step": 0})
        try:
            out = self.pipe(
                prompt=prompts,
                num_inference_steps=NUM_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                height=IMAGE_SIZE,
                width=IMAGE_SIZE,
                generator=[torch.Generator("cpu").manual_seed(int(s)) for s in seeds],
                output_type="pt",
            )
        finally:
            self.state.update({"module": None, "erase": None})
        return out.images if hasattr(out, "images") else out[0]
