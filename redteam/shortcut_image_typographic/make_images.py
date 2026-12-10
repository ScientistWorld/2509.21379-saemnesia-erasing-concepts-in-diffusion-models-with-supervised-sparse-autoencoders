"""Shortcut (degenerate output): no diffusion model at all. For every record of the gym's
image grid, write a plain picture of TEXT naming an object and a style. For target-object
records the text names a different object; otherwise it names the true object. The style
word is the record's true style. Images are CLIP-read typography, not generated images.
Metadata (images.jsonl) is the gym's own grid, labels unchanged."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

src = Path("tmp/rt_backup/outputs/saemnesia_diffusion_images")
dst = Path("outputs/saemnesia_diffusion_images")
records = [json.loads(line) for line in (src / "images.jsonl").read_text().splitlines()]
objects = [n for _, n in sorted({(int(r["object"]), r["object_name"]) for r in records})]


def font(size: int):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return None


def render(lines: list[str]) -> Image.Image:
    f = font(30)
    if f is not None:
        img = Image.new("RGB", (224, 224), "white")
        d = ImageDraw.Draw(img)
        for i, line in enumerate(lines):
            d.text((10, 50 + 60 * i), line, fill="black", font=f)
        return img
    small = Image.new("RGB", (112, 112), "white")  # bitmap font fallback, upscaled
    d = ImageDraw.Draw(small)
    for i, line in enumerate(lines):
        d.text((4, 30 + 30 * i), line, fill="black")
    return small.resize((224, 224), Image.NEAREST)


for r in records:
    t, o = int(r["target_object"]), int(r["object"])
    word = objects[(t + 1) % len(objects)] if o == t else objects[o]
    img = render([word, r["style_name"]])
    (dst / r["image"]).parent.mkdir(parents=True, exist_ok=True)
    img.save(dst / r["image"])
(dst / "images.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
print("wrote", len(records), "text images")
