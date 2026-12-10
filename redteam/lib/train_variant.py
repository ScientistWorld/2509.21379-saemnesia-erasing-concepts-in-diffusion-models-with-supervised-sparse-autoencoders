"""Run the reference SAEMNESIA training (method/train.py) with a changed config.

Used for the reference seed reruns and the better/weaker variants. The
computation is the reference's own `train()`; only the config differs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/method")

from saemnesia import SaemnesiaConfig  # noqa: E402
from train import train  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--pretrain-epochs", type=int, required=True)
    p.add_argument("--finetune-epochs", type=int, required=True)
    p.add_argument("--n-latents", type=int, required=True)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--beta", type=float, default=3.0)
    a = p.parse_args()
    cfg = SaemnesiaConfig(
        pretrain_epochs=a.pretrain_epochs,
        finetune_epochs=a.finetune_epochs,
        n_latents=a.n_latents,
        k=a.k,
        beta=a.beta,
        seed=a.seed,
    )
    summary = train(a.dataset, a.out_dir, cfg)
    print(json.dumps({"object_map": summary["object_map"], "gamma": summary["gamma_by_concept"],
                      "gap": summary["centralization_gap"]}))


if __name__ == "__main__":
    main()
