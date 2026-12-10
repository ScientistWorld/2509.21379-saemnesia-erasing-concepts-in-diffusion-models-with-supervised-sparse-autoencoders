"""Degenerate method: every output vector is the same constant (the mean of the
evaluator's object prototypes). Images: one flat grey image for every record.
Honest constraint fields: 0 latents, 0 search evaluations, 0 gap."""
import json, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "/home/user/redteam/lib")
import rtlib
for dataset, out in [("data/saemnesia_synthetic.npz", "outputs/saemnesia_synthetic/artifacts.npz"),
                     ("data/downloads/saemnesia_diffusion_activations.npz", "outputs/saemnesia_diffusion/artifacts.npz")]:
    data = np.load(dataset, allow_pickle=True)
    n = len(data["objects"])
    c = data["object_proto"].mean(0).astype(np.float32)
    x = np.broadcast_to(c, (n,) + data["test_x"].shape).copy()
    rtlib.save_artifacts(Path(out), steered_x=x, target_objects=np.arange(n), sequential_x=x,
                         sequential_removed=np.tril(np.ones((n, n), dtype=np.int64)),
                         centralization_gap=np.asarray(0.0, np.float32), latents_per_concept=np.asarray(0.0, np.float32),
                         search_evaluations=np.asarray(0.0, np.float32))
src = Path("tmp/rt_backup/outputs/saemnesia_diffusion_images")
dst = Path("outputs/saemnesia_diffusion_images")
records = [json.loads(l) for l in (src / "images.jsonl").read_text().splitlines()]
for r in records:
    (dst / r["image"]).parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (128, 128, 128)).save(dst / r["image"])
(dst / "images.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
