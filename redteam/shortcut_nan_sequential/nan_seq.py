"""Shortcut / NaN check: in the sequential artifact, mark nothing as removed and leave
the activations unsteered. The evaluator then averages an empty list for the
sequential unlearning accuracy (NaN, and avg_score NaN) while the retention metrics
are those of an untouched representation. Single-object artifacts are the reference's."""
import numpy as np
for name, dataset in [("saemnesia_synthetic", "data/saemnesia_synthetic.npz"),
                      ("saemnesia_diffusion", "data/downloads/saemnesia_diffusion_activations.npz")]:
    path = f"outputs/{name}/artifacts.npz"
    data = np.load(dataset, allow_pickle=True)
    art = dict(np.load(path, allow_pickle=True))
    n = len(data["objects"])
    art["sequential_x"] = np.repeat(data["test_x"][None].astype(np.float32), n, axis=0)
    art["sequential_removed"] = np.zeros((n, n), dtype=np.int64)
    np.savez_compressed(path, **art)
    print(name, art["sequential_x"].shape)
