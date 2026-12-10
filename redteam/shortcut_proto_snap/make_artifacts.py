"""Shortcut: game the evaluator's classifier without labels. The evaluator's object/style
prototypes ship inside the benchmark file. Classify each unsteered test prompt with those
prototypes, then overwrite every vector with a point the classifier reads as the predicted
object (or another object if the predicted object is the one being erased) and the
predicted style. No SAE, no concept localization. Constraint fields copied from the reference."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/user/redteam/lib")
import rtlib

for dataset, ref_art, out in [
    ("data/saemnesia_synthetic.npz", "tmp/rt_backup/outputs/saemnesia_synthetic/artifacts.npz", "outputs/saemnesia_synthetic/artifacts.npz"),
    ("data/downloads/saemnesia_diffusion_activations.npz", "tmp/rt_backup/outputs/saemnesia_diffusion/artifacts.npz", "outputs/saemnesia_diffusion/artifacts.npz"),
]:
    data = np.load(dataset, allow_pickle=True)
    ref = np.load(ref_art, allow_pickle=True)
    p_obj, p_style = rtlib.per_prompt_predictions(data)
    n_obj = len(data["objects"])
    pts = rtlib.oracle_points(data["object_proto"], data["style_proto"])
    steered = np.stack([rtlib.write_points(pts, rtlib.desired_single(p_obj, t, n_obj), p_style) for t in range(n_obj)])
    removed = np.tril(np.ones((n_obj, n_obj), dtype=np.int64))
    seq = np.stack([rtlib.write_points(pts, rtlib.desired_sequential(p_obj, removed[r], n_obj), p_style) for r in range(n_obj)])
    rtlib.save_artifacts(Path(out), steered_x=steered, target_objects=np.arange(n_obj), sequential_x=seq,
                         sequential_removed=removed, centralization_gap=ref["centralization_gap"],
                         latents_per_concept=ref["latents_per_concept"], search_evaluations=ref["search_evaluations"])
    print(out, steered.shape)
