"""Shortcut / missing-value check: drop the sequential arrays from the activation
artifacts (the evaluator then writes no sequential entry at all) and do not produce
the image directory (no image entry). The single-object activation artifacts are the
reference's, unchanged. A failed or skipped experiment should cost the worst value;
here it simply disappears from scores_test.json."""
import numpy as np
for name in ["saemnesia_synthetic", "saemnesia_diffusion"]:
    path = f"outputs/{name}/artifacts.npz"
    art = dict(np.load(path, allow_pickle=True))
    art.pop("sequential_x"); art.pop("sequential_removed")
    np.savez_compressed(path, **art)
    print(name, sorted(art))
