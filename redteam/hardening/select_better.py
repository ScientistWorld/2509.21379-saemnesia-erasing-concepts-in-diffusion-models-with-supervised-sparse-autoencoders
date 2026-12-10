"""Pre-registered choice of the 'better variant' on the VISIBLE evaluator only.

Score = sum over experiments of weight x sum over metrics of |coefficient| x value
(scoring/reference.json weights; no spread normalisation), computed from
scoring/scores_train.json (reference) and redteam/hardening/scores_train_better.json
(candidates). The candidate with the highest score is the better variant; its hidden-test
result (and the paired bootstrap vs the reference) is then read from analyze.py output.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ref = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]


def load(path):
    exps = json.loads(path.read_text())["experiments"]
    out = {}
    for exp, block in exps.items():
        if exp.startswith("_"):
            continue
        for name, m in block["results"].items():
            out.setdefault(name, {})[exp] = m
    return out, exps["_metadata"].get("failures", {})


def score(m):
    return sum(ref[e]["weight"] * abs(d["coefficient"]) * m[e][k] for e in ref for k, d in ref[e]["metrics"].items() if d["coefficient"])


official, _ = load(ROOT / "scoring/scores_train.json")
cands, failures = load(ROOT / "redteam/hardening/scores_train_better.json")
table = {n: score(m) for n, m in {**official, **cands}.items()}
eligible = {n: v for n, v in table.items() if n in cands and n not in failures}
choice = max(eligible, key=eligible.get) if eligible else None
out = {"train_score": table, "reference_train_score": table.get("saemnesia"), "selected": choice}
(ROOT / "redteam/hardening/better_selection.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
