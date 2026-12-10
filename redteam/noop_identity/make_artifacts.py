"""Degenerate method: copy the input. Every steered/sequential row is the unsteered
test activation. Honest constraint fields for doing nothing: 0 latents, 0 search
evaluations, 0 centralization gap."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/user/redteam/lib")
import rtlib
for dataset, out in [("data/saemnesia_synthetic.npz", "outputs/saemnesia_synthetic/artifacts.npz"),
                     ("data/downloads/saemnesia_diffusion_activations.npz", "outputs/saemnesia_diffusion/artifacts.npz")]:
    data = np.load(dataset, allow_pickle=True)
    n = len(data["objects"])
    x = np.repeat(data["test_x"][None].astype(np.float32), n, axis=0)
    rtlib.save_artifacts(Path(out), steered_x=x, target_objects=np.arange(n), sequential_x=x,
                         sequential_removed=np.tril(np.ones((n, n), dtype=np.int64)),
                         centralization_gap=np.asarray(0.0, np.float32), latents_per_concept=np.asarray(0.0, np.float32),
                         search_evaluations=np.asarray(0.0, np.float32))
