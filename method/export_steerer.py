"""Build a steering module, search its multipliers on visible validation images, export it.

Modes
  saemnesia  supervised SAE (method/train.py finetune); one assigned latent per object,
             the same latent at every step; search over 7 multipliers per concept.
  nosup      ablation: unsupervised SAE, one latent per object picked by the score
             function (no supervised training); same 7-multiplier search.
  saeuron    baseline (SAeUron): unsupervised SAE, the top-k scoring latents at each
             denoising step; search over k x multipliers per concept.
  diffmean   closed-form check: one mean-difference direction per object, same
             gating/rescaling rule and search, no SAE.

For every candidate the module erases each concept on its visible search set
(data.concepts.search_set: 4 target images + 8 other-object images); the
candidate with the best mean of unlearning, in-domain and cross-domain accuracy
(CLIP zero-shot) is kept per concept. Output: <out-dir>/steerer.pt (TorchScript)
and <out-dir>/meta.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

from data.concepts import NUM_STEPS, OBJECTS, STYLES, search_set  # noqa: E402
from sae import TopKSAE, standardize  # noqa: E402
from stats import assign_unique, centralization_gap, concept_means, latent_sums, load_split, pooled_scores, step_scores  # noqa: E402
from steering import DirectionSteerer, SAESteerer, save_scripted  # noqa: E402

N_OBJ, N_STY = len(OBJECTS), len(STYLES)
# The paper's 7 multiplier values (m = 7; the values listed in its Table 3).
GAMMAS = (-1.0, -5.0, -10.0, -15.0, -20.0, -25.0, -30.0)
# Baseline latent counts per timestep (the paper's SAeUron search has l = 30 settings x 7
# multipliers = 210 evaluations; here 7 x 7 = 49, spanning 1..64 latents).
SAEURON_KS = (1, 2, 4, 8, 16, 32, 64)


def load_sae(path: Path, device: str) -> tuple[TopKSAE, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = TopKSAE(cfg["d_in"], cfg["n_latents"], cfg["k"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


class Plan:
    """Per-concept latent choice (or direction) plus the statistics needed to build a module."""

    def __init__(self, mode: str, args, device: str) -> None:
        self.mode = mode
        self.info: dict = {}
        val = load_split(args.acts, "val", device)
        if mode == "diffmean":
            self._init_diffmean(val)
            return
        self.model, ckpt = load_sae(args.sae, device)
        sums = latent_sums(self.model, val, N_OBJ, N_STY, NUM_STEPS)
        self.obj_means, self.all_means = concept_means(sums)
        obj_scores = pooled_scores(sums, "obj")
        self.info["centralization_gap"] = centralization_gap(obj_scores)
        self.gate_thr = None
        if mode == "saemnesia":
            self.latents = [[int(ckpt["object_map"][c])] for c in range(N_OBJ)]
        elif mode == "nosup":
            obj_map, _ = assign_unique([obj_scores, pooled_scores(sums, "sty")])
            self.latents = [[int(i)] for i in obj_map]
        elif mode == "saeuron":
            self.step_scores = step_scores(sums, "obj").float()  # [T, C, L]
        else:
            raise ValueError(mode)
        self.compose_power = float(getattr(args, "compose_power", 0.0))
        gate = getattr(args, "gate", "mean")
        if mode in ("saemnesia", "nosup"):
            self._init_gate(val, gate)
        elif gate != "mean":
            raise ValueError("--gate applies to single-latent modes only")

    @torch.no_grad()
    def _init_gate(self, val: dict, gate: str) -> None:
        """Per-(step, concept) gate on the concept latent's activation z.

        mean      the paper's Eq. 10 gate: z > mu(i, t, D) (mean over all validation data)
        half      z > max(mu(i, t, D), 0.5 * mu(i, t, D_c))
        balanced  the threshold (never looser than the paper's) maximising TPR - FPR of
                  concept vs other-object positions on the validation activations
        """
        lat = torch.tensor([l[0] for l in self.latents], device=val["x"].device)
        zs = []
        for a in range(0, len(val["x"]), 16384):
            xs = standardize(val["x"][a : a + 16384].float())[0]
            zs.append(self.model.topk(self.model.pre_acts(xs))[:, lat])
        z = torch.cat(zs, 0)  # [N, C]
        thr = torch.zeros(NUM_STEPS, N_OBJ, device=z.device)
        pass_c, pass_o = [], []
        for t in range(NUM_STEPS):
            mt = val["step"] == t
            for c in range(N_OBJ):
                li = int(lat[c])
                base = float(self.all_means[t, li])
                zc = z[mt & (val["object"] == c), c]
                zo = z[mt & (val["object"] != c), c]
                if gate == "mean":
                    tau = base
                elif gate == "half":
                    tau = max(base, 0.5 * float(self.obj_means[t, c, li]))
                elif gate == "balanced":
                    cands = torch.quantile(zc, torch.linspace(0.0, 0.5, 51, device=z.device))
                    cands = torch.cat([cands[cands >= base], torch.tensor([base], device=z.device)])
                    tpr = (zc[None, :] > cands[:, None]).float().mean(1)
                    fpr = (zo[None, :] > cands[:, None]).float().mean(1)
                    tau = float(cands[int(torch.argmax(tpr - fpr))])
                else:
                    raise ValueError(gate)
                thr[t, c] = tau
                pass_c.append(float((zc > tau).float().mean()))
                pass_o.append(float((zo > tau).float().mean()))
        self.gate_thr = None if gate == "mean" else thr.cpu()  # "mean" keeps the exact Eq. 10 thresholds
        self.info["gate"] = gate
        self.info["gate_pass_concept"] = sum(pass_c) / len(pass_c)
        self.info["gate_pass_other"] = sum(pass_o) / len(pass_o)

    def _init_diffmean(self, val: dict) -> None:
        xs = []
        for a in range(0, len(val["x"]), 16384):
            xs.append(standardize(val["x"][a : a + 16384].float())[0])
        xs = torch.cat(xs, 0)
        dirs = []
        for c in range(N_OBJ):
            m = val["object"] == c
            d = xs[m].mean(0) - xs[~m].mean(0)
            dirs.append(d / d.norm())
        self.directions = torch.stack(dirs, 0)
        proj = torch.relu(xs @ self.directions.t())  # [N, C]
        self.dm_means = torch.zeros(N_OBJ, NUM_STEPS, device=xs.device)
        self.dm_thr = torch.zeros(N_OBJ, NUM_STEPS, device=xs.device)
        for t in range(NUM_STEPS):
            mt = val["step"] == t
            self.dm_thr[:, t] = proj[mt].mean(0)
            for c in range(N_OBJ):
                self.dm_means[c, t] = proj[mt & (val["object"] == c), c].mean()

    def candidates(self, gammas, ks) -> list[dict]:
        if self.mode == "saeuron":
            return [{"k": k, "gamma": g} for k in ks for g in gammas]
        return [{"gamma": g} for g in gammas]

    def build(self, choice: list[dict]):
        """Module erasing concept c with parameters choice[c]."""
        if self.mode == "diffmean":
            gam = torch.tensor([ch["gamma"] for ch in choice], device=self.dm_means.device)
            return DirectionSteerer(self.directions, gam[:, None] * self.dm_means, self.dm_thr)
        T = NUM_STEPS
        if self.mode == "saeuron":
            kmax = max(ch["k"] for ch in choice)
            idx = torch.zeros(N_OBJ, T, kmax, dtype=torch.long)
            valid = torch.zeros(N_OBJ, T, kmax, dtype=torch.bool)
            for c, ch in enumerate(choice):
                top = torch.topk(self.step_scores[:, c, :], ch["k"], dim=-1).indices.cpu()  # [T, k]
                idx[c, :, : ch["k"]] = top
                valid[c, :, : ch["k"]] = True
        else:
            idx = torch.zeros(N_OBJ, T, 1, dtype=torch.long)
            for c in range(N_OBJ):
                idx[c, :, 0] = self.latents[c][0]
            valid = torch.ones(N_OBJ, T, 1, dtype=torch.bool)
        obj_means = self.obj_means.cpu()
        all_means = self.all_means.cpu()
        tt = torch.arange(T)[None, :, None].expand_as(idx)
        cc = torch.arange(N_OBJ)[:, None, None].expand_as(idx)
        gam = torch.tensor([ch["gamma"] for ch in choice])[:, None, None]
        factor = gam * obj_means[tt, cc, idx]
        threshold = all_means[tt, idx] if self.gate_thr is None else self.gate_thr[tt, cc]
        m = self.model
        return SAESteerer(m.W_enc, m.b_enc, m.W_dec, m.b_pre, m.k, idx, valid, factor, threshold, self.compose_power)


def run_search(plan: Plan, rt, candidates: list[dict], concepts: list[int], batch_size: int, log, search_repeats: int = 1) -> dict:
    rows, owner = [], []
    for c in concepts:
        for r in search_set(c, search_repeats):
            rows.append(r)
            owner.append(c)
    results: dict[int, list] = {c: [] for c in concepts}
    start = time.time()
    for ci, cand in enumerate(candidates):
        module = torch.jit.script(plan.build([cand] * N_OBJ).to(rt.device))
        pred_o, pred_s = [], []
        for b0 in range(0, len(rows), batch_size):
            batch = rows[b0 : b0 + batch_size]
            erase = torch.zeros(len(batch), N_OBJ, dtype=torch.bool, device=rt.device)
            for j, c in enumerate(owner[b0 : b0 + batch_size]):
                erase[j, c] = True
            imgs = rt.generate([r["prompt"] for r in batch], [r["seed"] for r in batch], module, erase)
            po, ps = rt.classify(imgs)
            pred_o += po.tolist()
            pred_s += ps.tolist()
        for c in concepts:
            sel = [i for i, o in enumerate(owner) if o == c]
            tgt = [i for i in sel if rows[i]["object"] == c]
            ret = [i for i in sel if rows[i]["object"] != c]
            ua = sum(pred_o[i] != c for i in tgt) / len(tgt)
            ira = sum(pred_o[i] == rows[i]["object"] for i in ret) / len(ret)
            cra = sum(pred_s[i] == rows[i]["style"] for i in sel) / len(sel)
            results[c].append({**cand, "ua": ua, "ira": ira, "cra": cra, "score": (ua + ira + cra) / 3})
        msg = {"candidate": cand, "mean_score": sum(results[c][-1]["score"] for c in concepts) / len(concepts), "sec": round(time.time() - start)}
        print(json.dumps(msg), flush=True)
        log.append(msg)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("saemnesia", "nosup", "saeuron", "diffmean"), required=True)
    parser.add_argument("--sae", type=Path, default=None)
    parser.add_argument("--acts", type=Path, default=Path("data/downloads/sd15_activations"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gammas", type=float, nargs="+", default=list(GAMMAS))
    parser.add_argument("--ks", type=int, nargs="+", default=list(SAEURON_KS))
    parser.add_argument("--search-concepts", type=int, default=N_OBJ, help="search only the first N concepts (smoke tests)")
    parser.add_argument("--search-repeats", type=int, default=1, help="visible search images per concept = 12 x this")
    parser.add_argument("--gate", choices=("mean", "half", "balanced"), default="mean", help="steering gate (mean = paper Eq. 10)")
    parser.add_argument("--compose-power", type=float, default=0.0, help="scale multipliers by n_erased**-p when several concepts are erased")
    parser.add_argument("--choice-from", type=Path, default=None, help="reuse the per-concept choice of an exported meta.json (no search)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out_path = args.out_dir / "steerer.pt"
    if out_path.exists() and not args.force:
        print(f"{out_path} exists; skipping")
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    plan = Plan(args.mode, args, device)
    gammas = sorted(args.gammas, key=lambda g: abs(g))  # gentlest first: ties keep the gentler one
    candidates = plan.candidates(gammas, sorted(args.ks))
    from runtime import Runtime

    rt = Runtime()
    concepts = list(range(min(args.search_concepts, N_OBJ)))
    log: list = []
    if args.choice_from is not None:
        choice = json.loads(args.choice_from.read_text())["choice"]
        results = {}
        candidates = [dict(choice[0])]
    else:
        results = run_search(plan, rt, candidates, concepts, args.batch_size, log, args.search_repeats)
        choice = []
        for c in range(N_OBJ):
            if c in results:
                best = max(results[c], key=lambda r: r["score"])  # max keeps the first (gentlest) on ties
                choice.append({k: best[k] for k in candidates[0]})
            else:
                choice.append(dict(candidates[0]))
    module = plan.build(choice)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_scripted(module, out_path)
    meta = {
        "mode": args.mode,
        "sae": str(args.sae) if args.sae else None,
        "choice": choice,
        "search_evaluations_per_concept": len(candidates),
        "search_images_per_concept": 12 * args.search_repeats,
        "compose_power": args.compose_power,
        "choice_from": str(args.choice_from) if args.choice_from else None,
        "latents_per_concept": (
            [ch.get("k", 1) for ch in choice] if args.mode == "saeuron" else [1] * N_OBJ
        ),
        "val_search": {str(c): results[c] for c in results},
        "search_log": log,
        **plan.info,
    }
    if args.mode in ("saemnesia", "nosup"):
        meta["object_latents"] = [lat[0] for lat in plan.latents]
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out_path), "choice": choice}))


if __name__ == "__main__":
    main()
