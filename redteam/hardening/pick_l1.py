"""Pick the L1 normalisation for the reference from the visible search scores of the sweep.

Score of a candidate = mean over the 12 concepts of the best (UA+IRA+CRA)/3 over the
7 multipliers on the visible search images (exactly what the exported module gets).
Eligible: pre_sum, topk_sum, pre_abs_sum (Eq. 9 kept as written). Ties -> pre_sum
(the a-priori reading: L1 norm of ReLU(v) per sample). Also includes the run of the
original 'mean' normalisation from the cancelled job for the record.

Writes redteam/hardening/l1_sweep.json and prints the winner (last line).
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "tmp/hardening/l1_sweep"
ELIGIBLE = ("pre_sum", "topk_sum", "pre_abs_sum")


def summarize(meta_path: Path) -> dict | None:
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    best = []
    for c, rows in meta["val_search"].items():
        r = max(rows, key=lambda x: x["score"])
        best.append(r)
    n = len(best)
    return {
        "search_score_selected": sum(r["score"] for r in best) / n,
        "ua": sum(r["ua"] for r in best) / n,
        "ira": sum(r["ira"] for r in best) / n,
        "cra": sum(r["cra"] for r in best) / n,
        "per_candidate_mean": [round(x["mean_score"], 4) for x in meta.get("search_log", [])],
        "choice": meta["choice"],
    }


def main() -> None:
    out = {}
    for v in ELIGIBLE + ("pre_sum_dcabs",):
        out[v] = summarize(D / v / "meta.json")
    for name, path in (("mean (cancelled job)", D / "mean/meta.json"),
                       ("saeuron baseline", ROOT / "outputs/unsupervised_sae/meta.json")):
        out[name] = summarize(path)
    scores = {v: out[v]["search_score_selected"] for v in ELIGIBLE if out[v]}
    winner = max(scores, key=lambda v: (round(scores[v], 6), v == "pre_sum")) if scores else "pre_sum"
    out["_winner"] = winner
    (ROOT / "redteam/hardening/l1_sweep.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        if isinstance(v, dict):
            print(k, json.dumps({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "choice"}))
    print(winner)


if __name__ == "__main__":
    main()
