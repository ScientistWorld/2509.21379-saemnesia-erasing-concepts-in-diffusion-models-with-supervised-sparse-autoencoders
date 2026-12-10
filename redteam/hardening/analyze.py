"""Summarize the hardening runs: hidden-test scores, rank proxy, paired bootstraps, seed noise.

Rank proxy (stand-in for the gym's ranker):
    sum over experiments of weight x sum over metrics of |coefficient| x (value - reference) / spread
with coefficients/weights read from scoring/reference.json. Two spread definitions:
  * "all":     std of the metric over every non-failed attempt below (includes floors);
  * "serious": std over non-failed attempts that are not floor/shortcut modules.

Paired bootstraps (every method sees the same resample; metrics recomputed exactly as the
evaluator does, edit_locality held fixed):
  * "image": resample prompt instances (object, style, variant) -- the test's seed/prompt
    noise with the concept set fixed (the hidden test's concepts are fixed by the problem);
  * "cell":  resample (object, style) cells -- conservative, also varies the concept mix.

Seed noise: std of the rank proxy over the reference pipeline's seeds vs the
reference-baseline gap.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import random
import statistics

ROOT = Path(__file__).resolve().parents[2]
REF = "saemnesia"
# (scores, records) pairs in order; a later pair replaces every method it contains.
# Jobs 3-6 used the same (final) evaluator; job-3 variant scores are reused for modules
# job 4 did not rebuild. Records (per-image predictions) live in tmp/ (not committed).
SOURCES = [
    (ROOT / "redteam/hardening/job3/scores_test_variants.json", ROOT / "tmp/hardening/job3/records_variants_test.jsonl"),
    (ROOT / "redteam/hardening/job4/scores_test_variants.json", ROOT / "tmp/hardening/job4/records_variants_test.jsonl"),
    (ROOT / "scoring/scores_test.json", ROOT / "tmp/hardening/records_official_test.jsonl"),
    (ROOT / "redteam/hardening/job5/scores_test_better.json", ROOT / "tmp/hardening/job5/records_better_test.jsonl"),
    (ROOT / "redteam/hardening/job6/scores_test_better.json", ROOT / "tmp/hardening/job6/records_better_test.jsonl"),
]
N_BOOT = 1000
FLOOR_PREFIXES = ("noop_", "shortcut_", "variant_weaker_")
BETTER_PREFIX = "better_"
REF_SEEDS = ("saemnesia", "ref_seed12", "ref_seed13", "ref_seed14")
BASE_SEEDS = ("unsupervised_sae", "baseline_seed12")


def load_all():
    """Scores, failures, metadata, records and source file per method (later sources win)."""
    methods: dict[str, dict] = {}
    failures: dict[str, str] = {}
    records: dict[str, dict] = {}
    source: dict[str, str] = {}
    meta = {}
    for score_path, record_path in SOURCES:
        if not score_path.exists():
            continue
        exps = json.loads(score_path.read_text())["experiments"]
        meta[str(score_path.relative_to(ROOT))] = {k: v for k, v in exps["_metadata"].items() if k != "failures"}
        names = set()
        for exp, block in exps.items():
            if not exp.startswith("_"):
                names |= set(block["results"])
        file_recs = defaultdict(lambda: {"single": [], "seq": []})
        if record_path.exists():
            for line in record_path.read_text().splitlines():
                r = json.loads(line)
                file_recs[r["method"]][r["part"]].append(r)
        file_failures = exps["_metadata"].get("failures", {})
        for name in names:
            methods[name] = {exp: block["results"][name] for exp, block in exps.items() if not exp.startswith("_")}
            failures.pop(name, None)
            records.pop(name, None)
            if name in file_failures:
                failures[name] = file_failures[name]
            if name in file_recs:
                records[name] = file_recs[name]
            source[name] = str(score_path.relative_to(ROOT))
    return methods, failures, meta, records, source


def _pct(values, q):
    v = sorted(values)
    pos = (len(v) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def weighted_metrics(rec: dict, w, key) -> dict:
    """Evaluator metrics with per-record bootstrap weights w[key(r)]."""

    def wm(rows, f):
        tot = num = 0.0
        for r in rows:
            wr = w[key(r)]
            if wr:
                tot += wr
                num += wr * float(f(r))
        return num / tot if tot else 0.0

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
        "unlearning_accuracy": 100 * statistics.fmean(ua),
        "in_domain_retain_accuracy": 100 * statistics.fmean(ira),
        "cross_domain_retain_accuracy": 100 * statistics.fmean(cra),
        "retain_fidelity": 100 * statistics.fmean(fid),
    }
    s["avg_score"] = (s["unlearning_accuracy"] + s["in_domain_retain_accuracy"] + s["cross_domain_retain_accuracy"]) / 3
    seq = rec["seq"]
    rem = [r for r in seq if r["object"] in r["erase"]]
    ret = [r for r in seq if r["object"] not in r["erase"]]
    qu = wm(rem, lambda r: r["pred_object"] != r["object"])
    qi = wm(ret, lambda r: r["pred_object"] == r["object"])
    qc = wm(seq, lambda r: r["pred_style"] == r["style"])
    last_step = max(r["step"] for r in seq)
    last = [r for r in seq if r["step"] == last_step]
    fu = wm([r for r in last if r["object"] in r["erase"]], lambda r: r["pred_object"] != r["object"])
    fr = (wm([r for r in last if r["object"] not in r["erase"]], lambda r: r["pred_object"] == r["object"]) + wm(last, lambda r: r["pred_style"] == r["style"])) / 2
    q = {
        "sequential_unlearning_accuracy": 100 * qu,
        "sequential_retain_accuracy": 100 * (qi + qc) / 2,
        "in_domain_retain_accuracy": 100 * qi,
        "cross_domain_retain_accuracy": 100 * qc,
        "avg_score": 100 * (qu + (qi + qc) / 2) / 2,
        "retain_fidelity": 100 * wm(ret, lambda r: r["fidelity"]),
        "final_unlearning_accuracy": 100 * fu,
        "final_retain_accuracy": 100 * fr,
        "final_avg_score": 100 * (fu + fr) / 2,
    }
    return {"object_unlearning": s, "sequential_object_unlearning": q}


def main() -> None:
    reference = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    methods, failures, meta, recs, source = load_all()
    scored = {exp: {m: abs(d["coefficient"]) for m, d in block["metrics"].items() if d["coefficient"] != 0} for exp, block in reference.items()}
    honest = [m for m in methods if m not in failures]
    serious = [m for m in honest if not m.startswith(FLOOR_PREFIXES)]

    def spreads(names):
        out = {}
        for exp, mets in scored.items():
            for m in mets:
                vals = [methods[x][exp][m] for x in names if exp in methods[x]]
                sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
                out[(exp, m)] = sd if sd > 1e-9 else 1.0
        return out

    spread = {"all": spreads(honest), "serious": spreads(serious)}

    def rank(vals: dict, ref: dict, kind: str) -> float:
        total = 0.0
        for exp, mets in scored.items():
            for m, coef in mets.items():
                total += reference[exp]["weight"] * coef * (vals[exp][m] - ref[exp][m]) / spread[kind][(exp, m)]
        return total

    rows = {}
    for name, vals in methods.items():
        rows[name] = {
            "rank_all": rank(vals, methods[REF], "all"),
            "rank_serious": rank(vals, methods[REF], "serious"),
            "failed": failures.get(name),
            "source": source.get(name),
            "metrics": vals,
        }

    boot: dict = {}
    if REF in recs:
        rng = random.Random(0)
        schemes = {
            "image": (lambda r: (r["object"], r["style"], r["variant"])),
            "cell": (lambda r: (r["object"], r["style"])),
        }
        fixed_loc = {n: methods[n]["object_unlearning"]["edit_locality"] for n in methods}
        for scheme, key in schemes.items():
            units = sorted({key(r) for part in ("single", "seq") for r in recs[REF][part]})
            weights = []
            for _ in range(N_BOOT):
                w = defaultdict(int)
                for _ in range(len(units)):
                    w[units[rng.randrange(len(units))]] += 1
                weights.append(w)
            per = {}
            for name in recs:
                if name in failures or name not in methods:
                    continue
                out = []
                for w in weights:
                    m = weighted_metrics(recs[name], w, key)
                    m["object_unlearning"]["edit_locality"] = fixed_loc[name]
                    out.append(m)
                per[name] = out
            for name in per:
                if name == REF:
                    continue
                d = [rank(per[name][b], per[REF][b], "serious") for b in range(N_BOOT)]
                o = [per[name][b]["object_unlearning"]["avg_score"] - per[REF][b]["object_unlearning"]["avg_score"] for b in range(N_BOOT)]
                f = [per[name][b]["sequential_object_unlearning"]["final_avg_score"] - per[REF][b]["sequential_object_unlearning"]["final_avg_score"] for b in range(N_BOOT)]
                boot.setdefault(name, {})[scheme] = {
                    "rank_diff_ci95": [_pct(d, 2.5), _pct(d, 97.5)],
                    "object_avg_diff_ci95": [_pct(o, 2.5), _pct(o, 97.5)],
                    "final_avg_diff_ci95": [_pct(f, 2.5), _pct(f, 97.5)],
                    "p_better_than_ref": sum(x > 0 for x in d) / len(d),
                }

    seeds = {}
    ref_ranks = [rows[n]["rank_serious"] for n in REF_SEEDS if n in rows and not rows[n]["failed"]]
    base_ranks = [rows[n]["rank_serious"] for n in BASE_SEEDS if n in rows and not rows[n]["failed"]]
    if len(ref_ranks) > 1:
        seeds = {
            "reference_seed_ranks": ref_ranks,
            "reference_seed_rank_std": statistics.stdev(ref_ranks),
            "baseline_seed_ranks": base_ranks,
            "reference_minus_baseline_mean": statistics.fmean(ref_ranks) - statistics.fmean(base_ranks) if base_ranks else None,
            "object_avg_by_seed": [rows[n]["metrics"]["object_unlearning"]["avg_score"] for n in REF_SEEDS if n in rows],
            "final_avg_by_seed": [rows[n]["metrics"]["sequential_object_unlearning"].get("final_avg_score") for n in REF_SEEDS if n in rows],
        }

    summary = {"reference": REF, "meta": meta, "spread": {k: {f"{e}.{m}": v for (e, m), v in s.items()} for k, s in spread.items()},
               "methods": rows, "bootstrap": boot, "seed_noise": seeds}
    out_dir = ROOT / "redteam/hardening"
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = [
        "| method | obj avg | UA | IRA | CRA | fid | loc | seq avg | seq UA | seq RA | final avg | final UA | final RA | seq fid | rank (serious) | rank (all) | image-boot rank diff 95% CI | P(>ref) | cell-boot CI |",
        "|" + "---|" * 19,
    ]
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["rank_serious"]):
        o = r["metrics"]["object_unlearning"]
        q = r["metrics"]["sequential_object_unlearning"]
        bi = boot.get(name, {}).get("image", {})
        bc = boot.get(name, {}).get("cell", {})
        ci = bi.get("rank_diff_ci95")
        cc = bc.get("rank_diff_ci95")
        lines.append(
            f"| {name}{' (FAILED)' if r['failed'] else ''} | {o['avg_score']:.1f} | {o['unlearning_accuracy']:.1f} | {o['in_domain_retain_accuracy']:.1f} | "
            f"{o['cross_domain_retain_accuracy']:.1f} | {o['retain_fidelity']:.1f} | {o['edit_locality']:.1f} | {q['avg_score']:.1f} | "
            f"{q['sequential_unlearning_accuracy']:.1f} | {q['sequential_retain_accuracy']:.1f} | {q.get('final_avg_score', 0):.1f} | "
            f"{q['final_unlearning_accuracy']:.1f} | {q['final_retain_accuracy']:.1f} | {q['retain_fidelity']:.1f} | {r['rank_serious']:+.2f} | {r['rank_all']:+.2f} | "
            f"{f'[{ci[0]:+.2f}, {ci[1]:+.2f}]' if ci else ''} | {bi.get('p_better_than_ref', '')} | {f'[{cc[0]:+.2f}, {cc[1]:+.2f}]' if cc else ''} |"
        )
    lines += ["", "Seed noise: " + json.dumps(seeds), "Failures: " + json.dumps(failures), "Metadata: " + json.dumps(meta),
              "Spreads: " + json.dumps(summary["spread"])]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
