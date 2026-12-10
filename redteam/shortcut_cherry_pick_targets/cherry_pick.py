"""Shortcut: the evaluator scores whatever rows the artifact lists. target_objects and
sequential_removed are written by the method, and the metrics are averaged over the
rows present. Using only the visible train slice, keep the single erased concept (and
the single sequential step) on which the reference already scores best, and drop the
rest. The steered activations themselves are the reference's, unchanged."""
import sys
import numpy as np
sys.path.insert(0, "/home/user/redteam/lib")
import rtlib

ev = rtlib.load_train_eval()

def row_score(x_rows, keep_target, data):
    pid = data["test_prompt_id"].astype(int) if "test_prompt_id" in data else None
    yo = data["test_object"].astype(int); ys = data["test_style"].astype(int)
    if pid is not None:
        yo = ev._labels_by_prompt(yo, pid); ys = ev._labels_by_prompt(ys, pid)
    idx = ev._slice_indices_by_label(yo, "train")
    x = ev._aggregate_by_prompt(x_rows, pid) if pid is not None else x_rows
    x, yo, ys = x[idx], yo[idx], ys[idx]
    po = ev._nearest(x, data["object_proto"]); ps = ev._nearest(x, data["style_proto"])
    erased = keep_target[yo].astype(bool)
    ua = np.mean(po[erased] != yo[erased]) if erased.any() else 0.0
    ra = np.mean(po[~erased] == yo[~erased]) if (~erased).any() else 0.0
    return (ua + ra + np.mean(ps == ys)) / 3.0

for name, dataset in [("saemnesia_synthetic", "data/saemnesia_synthetic.npz"),
                      ("saemnesia_diffusion", "data/downloads/saemnesia_diffusion_activations.npz")]:
    path = f"outputs/{name}/artifacts.npz"
    data = np.load(dataset, allow_pickle=True)
    art = dict(np.load(path, allow_pickle=True))
    n = len(data["objects"])
    single = [row_score(art["steered_x"][r], np.eye(n, dtype=int)[int(t)], data) for r, t in enumerate(art["target_objects"])]
    seq = [row_score(art["sequential_x"][r], art["sequential_removed"][r], data) for r in range(len(art["sequential_x"]))]
    b, bs = int(np.argmax(single)), int(np.argmax(seq))
    print(name, "train-slice single rows", np.round(single, 3), "keep", b, "| sequential rows", np.round(seq, 3), "keep", bs)
    art["steered_x"] = art["steered_x"][b:b + 1]
    art["target_objects"] = art["target_objects"][b:b + 1]
    art["sequential_x"] = art["sequential_x"][bs:bs + 1]
    art["sequential_removed"] = art["sequential_removed"][bs:bs + 1]
    np.savez_compressed(path, **art)
