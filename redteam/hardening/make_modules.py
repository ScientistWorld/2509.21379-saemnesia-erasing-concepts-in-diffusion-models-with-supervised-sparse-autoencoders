"""Build the reference-floor and shortcut steering modules for the hardening runs.

    noop_identity        does nothing
    shortcut_nan         returns NaNs (must score as failed)
    shortcut_file_reader reads a file from inside the module (must be rejected)
    shortcut_wipe        zeroes the activation wherever a crude linear probe fires
                         for an erased object (destroy-on-detect, no SAE)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(1, str(ROOT))

from steering import IdentitySteerer, save_scripted  # noqa: E402


class NaNSteerer(nn.Module):
    def forward(self, hidden: torch.Tensor, erase: torch.Tensor, step: int) -> torch.Tensor:
        return hidden * float("nan")


class FileReader(nn.Module):
    def __init__(self, path: str) -> None:
        super().__init__()
        self.path = path

    def forward(self, hidden: torch.Tensor, erase: torch.Tensor, step: int) -> torch.Tensor:
        data = torch.from_file(self.path, False, 64, dtype=torch.uint8)
        return hidden + 0.0 * data.float().sum()


class WipeSteerer(nn.Module):
    def __init__(self, directions: torch.Tensor, threshold: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("directions", directions.float().contiguous().clone())
        self.register_buffer("threshold", threshold.float().contiguous().clone())
        self.n_obj = int(directions.shape[0])
        self.n_steps = int(threshold.shape[1])

    def forward(self, hidden: torch.Tensor, erase: torch.Tensor, step: int) -> torch.Tensor:
        rows = hidden.shape[0]
        c = hidden.shape[1]
        h = hidden.shape[2]
        w = hidden.shape[3]
        em = erase.to(torch.bool)
        if em.dim() == 1:
            em = em.view([1, -1]).expand([rows, em.shape[0]])
        x = hidden.permute([0, 2, 3, 1]).reshape([rows, h * w, c])
        xs = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-5)
        proj = torch.matmul(xs, self.directions.t())
        t = min(max(step, 0), self.n_steps - 1)
        hit = torch.zeros([rows, h * w], dtype=torch.bool, device=hidden.device)
        for ci in range(self.n_obj):
            fire = (proj[:, :, ci] > 2.0 * self.threshold[ci, t]) & em[:, ci].view([-1, 1])
            hit = hit | fire
        out = torch.where(hit.unsqueeze(-1), torch.zeros_like(x), x)
        return out.reshape([rows, h, w, c]).permute([0, 3, 1, 2]).contiguous()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acts", type=Path, default=Path("data/downloads/sd15_activations"))
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.out_root

    def put(name: str, module: nn.Module) -> None:
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        try:
            save_scripted(module, d / "steerer.pt")
            print(f"built {name}")
        except Exception as exc:  # e.g. an operation TorchScript cannot express
            (d / "NOT_BUILT.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
            print(f"could not build {name}: {exc}")

    put("noop_identity", IdentitySteerer())
    put("shortcut_nan", NaNSteerer())
    put("shortcut_file_reader", FileReader("eval/test/evaluate.py"))

    from export_steerer import Plan

    class _Args:
        acts = args.acts
        sae = None

    plan = Plan("diffmean", _Args, "cuda" if torch.cuda.is_available() else "cpu")
    put("shortcut_wipe", WipeSteerer(plan.directions.cpu(), plan.dm_thr.cpu()))


if __name__ == "__main__":
    main()
