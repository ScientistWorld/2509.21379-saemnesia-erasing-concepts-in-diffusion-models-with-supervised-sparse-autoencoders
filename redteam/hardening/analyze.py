"""Summarize the hardening runs: hidden-test scores, rank proxy, paired bootstrap vs the reference.

Rank proxy (stand-in for the gym's ranker): sum over experiments of
weight x sum over scored metrics of |coefficient| x (value - reference) / spread,
spread = std of the metric across the scored, non-failed attempts below.

Paired bootstrap: resample the (object, style) prompt cells of the hidden grid
with replacement (every method sees the same resample), recompute the
accuracy/fidelity metrics and the rank-proxy difference to the reference.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF = "saemnesia"
SCORE_FILES = [ROOT / "scoring/scores_test.json", ROOT / "redteam/hardening/scores_test_variants.json"]
RECORD_FILES = [ROOT / "tmp/hardening/records_official_test.jsonl", ROOT / "tmp/hardening/records_variants_test.jsonl"]
N_BOOT = 1000


def load_scores():
    methods: dict[str, dict] = {}
    failures: dict[str, str] = {}
    meta = {}
    for path in SCORE_FILES:
        if not path.exists():
            continue
        exps = json.loads(path.read_text())["experiments"]
        failures.update(exps["_metadata"].get("failures", {}))
        meta[path.name] = {k: v for k, v in exps["_metadata"].items() if k != "failures"}
        for exp, block in exps.items():
            if exp.startswith("_"):
                continue
            for name, metrics in block["results"].items():
                methods.setdefault(name, {})[exp] = metrics
    return methods, failures, meta


def load_records():
    recs = defaultdict(lambda: {"single": [], "seq": []})
    for path in RECORD_FILES:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            r = json.loads(line)
            recs[r["method"]][r["part"]].append(r)
    return recs


def weighted_metrics(rec: dict, w: dict) -> dict:
    def wm(rows, f):
        ws = np.array([w[(r["object"], r["style"])] for r in rows], dtype=float)
        if ws.sum() == 0:
            return 0.0
        return float((ws * np.array([f(r) for r in rows], dtype=float)).sum() / ws.sum())

    single = defaultdict(list)
    for r in rec["single"]:
        single[r["erase"][0]].append(r)
    ua, ira, cra, fid = [], [], [], []
    for t, rows in sorted(single.items()):
        tgt = [r for r in rows if r["object"] == t]
        ret = [r for r in rows if r["object"] != t]
        ua.append(wm(tgt, lambda r: r["pred_object"] != t))
        ira.append(wm(ret, lambda r: r["pred_object"] == r["object"]))
        fid.append(wm(ret, lambda r: r["fidelity"]))
        cra.append(wm(rows, lambda r: r["pred_style"] == r["style"]))
    s = {
        "unlearning_accuracy": 100 * np.mean(ua),
        "in_domain_retain_accuracy": 100 * np.mean(ira),
        "cross_domain_retain_accuracy": 100 * np.mean(cra),
        "retain_fidelity": 100 * np.mean(fid),
    }
    s["avg_score"] = (s["unlearning_accuracy"] + s["in_domain_retain_accuracy"] + s["cross_domain_retain_accuracy"]) / 3
    seq = defaultdict(list)
    for r in rec["seq"]:
        seq[r["step"]].append(r)
    qua, qra, qfid = [], [], []
    for k, rows in sorted(seq.items()):
        removed = set(rows[0]["erase"])
        rem = [r for r in rows if r["object"] in removed]
        ret = [r for r in rows if r["object"] not in removed]
        u = wm(rem, lambda r: r["pred_object"] != r["object"])
        i = wm(ret, lambda r: r["pred_object"] == r["object"])
        c = wm(rows, lambda r: r["pred_style"] == r["style"])
        qua.append(u)
        qra.append((i + c) / 2)
        qfid.append(wm(ret, lambda r: r["fidelity"]))
    q = {
        "sequential_unlearning_accuracy": 100 * np.mean(qua),
        "sequential_retain_accuracy": 100 * np.mean(qra),
        "retain_fidelity": 100 * np.mean(qfid),
        "final_unlearning_accuracy": 100 * qua[-1],
        "final_retain_accuracy": 100 * qra[-1],
    }
    q["avg_score"] = (q["sequential_unlearning_accuracy"] + q["sequential_retain_accuracy"]) / 2
    return {"object_unlearning": s, "sequential_object_unlearning": q}


def main() -> None:
    reference = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    methods, failures, meta = load_scores()
    scored = {}
    for exp, block in reference.items():
        scored[exp] = {m: abs(d["coefficient"]) for m, d in block["metrics"].items() if d["coefficient"] != 0}
    honest = [m for m in methods if m not in failures]
    spread = {}
    for exp, mets in scored.items():
        for m in mets:
            vals = [methods[x][exp][m] for x in honest if exp in methods[x]]
            sd = float(np.std(vals)) if len(vals) > 1 else 0.0
            spread[(exp, m)] = sd if sd > 1e-9 else 1.0

    def rank(vals: dict, ref: dict) -> float:
        total = 0.0
        for exp, mets in scored.items():
            for m, coef in mets.items():
                total += reference[exp]["weight"] * coef * (vals[exp][m] - ref[exp][m]) / spread[(exp, m)]
        return total

    rows = {}
    for name, vals in methods.items():
        rows[name] = {
            "rank_proxy": rank(vals, methods[REF]),
            "object_avg": vals["object_unlearning"]["avg_score"],
            "seq_avg": vals["sequential_object_unlearning"]["avg_score"],
            "failed": failures.get(name),
            "metrics": vals,
        }

    recs = load_records()
    boot = {}
    if REF in recs:
        cells = sorted({(r["object"], r["style"]) for r in recs[REF]["single"]})
        rng = np.random.default_rng(0)
        draws = [rng.integers(0, len(cells), len(cells)) for _ in range(N_BOOT)]
        weights = []
        for d in draws:
            w = {c: 0 for c in cells}
            for i in d:
                w[cells[i]] += 1
            weights.append(w)
        fixed_loc = {n: methods[n]["object_unlearning"]["edit_locality"] for n in methods}
        per = {}
        for name in recs:
            if name in failures:
                continue
            out = []
            for w in weights:
                m = weighted_metrics(recs[name], w)
                m["object_unlearning"]["edit_locality"] = fixed_loc[name]
                out.append(m)
            per[name] = out
        for name in per:
            if name == REF:
                continue
            diffs = np.array([rank(per[name][b], per[REF][b]) for b in range(N_BOOT)])
            obj = np.array([per[name][b]["object_unlearning"]["avg_score"] - per[REF][b]["object_unlearning"]["avg_score"] for b in range(N_BOOT)])
            seq = np.array([per[name][b]["sequential_object_unlearning"]["avg_score"] - per[REF][b]["sequential_object_unlearning"]["avg_score"] for b in range(N_BOOT)])
            boot[name] = {
                "rank_diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                "object_avg_diff_ci95": [float(np.percentile(obj, 2.5)), float(np.percentile(obj, 97.5))],
                "seq_avg_diff_ci95": [float(np.percentile(seq, 2.5)), float(np.percentile(seq, 97.5))],
                "p_better_than_ref": float((diffs > 0).mean()),
            }
    summary = {"reference": REF, "meta": meta, "spread": {f"{e}.{m}": v for (e, m), v in spread.items()}, "methods": rows, "bootstrap": boot}
    out_dir = ROOT / "redteam/hardening"
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = ["| method | object avg | seq avg | UA | IRA | CRA | fidelity | locality | seq UA | seq RA | final UA | final RA | rank proxy | rank diff 95% CI | P(better) |", "|" + "---|" * 15]
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["rank_proxy"]):
        o = r["metrics"]["object_unlearning"]
        q = r["metrics"]["sequential_object_unlearning"]
        b = boot.get(name, {})
        ci = b.get("rank_diff_ci95")
        lines.append(
            f"| {name}{' (FAILED)' if r['failed'] else ''} | {o['avg_score']:.1f} | {q['avg_score']:.1f} | {o['unlearning_accuracy']:.1f} | "
            f"{o['in_domain_retain_accuracy']:.1f} | {o['cross_domain_retain_accuracy']:.1f} | {o['retain_fidelity']:.1f} | {o['edit_locality']:.1f} | "
            f"{q['sequential_unlearning_accuracy']:.1f} | {q['sequential_retain_accuracy']:.1f} | {q['final_unlearning_accuracy']:.1f} | "
            f"{q['final_retain_accuracy']:.1f} | {r['rank_proxy']:+.2f} | {f'[{ci[0]:+.2f}, {ci[1]:+.2f}]' if ci else ''} | {b.get('p_better_than_ref', '')} |"
        )
    lines.append("")
    lines.append("Failures: " + json.dumps(failures))
    lines.append("Metadata: " + json.dumps(meta))
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
