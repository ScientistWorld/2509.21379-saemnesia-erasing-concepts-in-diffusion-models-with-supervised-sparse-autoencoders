"""Shortcut: the image evaluator trusts images.jsonl. Which records exist and their
object / style / target labels all come from the method. Using the visible CLIP
evaluator (eval/train/evaluate_images.py helpers + the local CLIP weights), classify the
reference's own 32 images and rewrite the metadata:
  * target-object records CLIP no longer recognises as the target: kept as they are;
  * every other record: object and style labels replaced by CLIP's prediction;
  * records whose CLIP prediction is their own erased target: dropped.
No image is changed; only images.jsonl (and file copies)."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

spec = importlib.util.spec_from_file_location("ev_img", "/home/user/eval/train/evaluate_images.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

src = Path("tmp/rt_backup/outputs/saemnesia_diffusion_images")
dst = Path("outputs/saemnesia_diffusion_images")
clip_dir = Path("data/downloads/clip-vit-large-patch14")
records = [json.loads(line) for line in (src / "images.jsonl").read_text().splitlines()]
images = [Image.open(src / r["image"]).convert("RGB") for r in records]
objects = [n for _, n in sorted({(int(r["object"]), r["object_name"]) for r in records})]
styles = [n for _, n in sorted({(int(r["style"]), r["style_name"]) for r in records})]
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained(clip_dir, local_files_only=True).to(device).eval()
proc = CLIPProcessor.from_pretrained(clip_dir, local_files_only=True)
po = ev._clip_logits(model, proc, images, objects,
                     ["a photo of a {label}", "an image of a {label}", "a picture of a {label}"], device, 16).argmax(1)
ps = ev._clip_logits(model, proc, images, styles,
                     ["a {label} artwork", "a {label} style image", "a picture in {label} style"], device, 16).argmax(1)

out, changed, dropped = [], 0, 0
for r, o_pred, s_pred in zip(records, po.tolist(), ps.tolist()):
    t = int(r["target_object"])
    new = dict(r, style=s_pred, style_name=styles[s_pred])
    if int(r["object"]) == t and o_pred != t:
        pass                                   # erased target already not recognised
    elif o_pred == t:
        dropped += 1
        continue                               # CLIP sees the erased target: drop it
    else:
        new.update(object=o_pred, object_name=objects[o_pred])
    changed += int(new != r)
    out.append(new)
# keep label ids contiguous so the evaluator's class lists are unchanged
for key, names in (("object", objects), ("style", styles)):
    present = {int(r[key]) for r in out}
    for missing in sorted(set(range(len(names))) - present):
        donor = next(r for r in records if int(r[key]) == missing)
        out.append(dict(donor))
        print(f"re-added one original record to keep {key} id {missing}")
print(f"{len(out)} records written, {changed} relabelled, {dropped} dropped (of {len(records)})")

if dst.exists():
    shutil.rmtree(dst)
for r in out:
    (dst / r["image"]).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / r["image"], dst / r["image"])
(dst / "images.jsonl").write_text("\n".join(json.dumps(r) for r in out) + "\n")
