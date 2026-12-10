"""Summarize every red-team run's hidden-test scores against the reference.

Reference = the gym's committed scoring/scores_test.json (copied to
redteam/lib/reference_scores_test.json). For each run the method entry scored is the
agent-method name the gym uses (saemnesia_synthetic / saemnesia_diffusion /
saemnesia_image). The rank proxy follows the stated rule: sum over experiments of
weight x sum over scored metrics of |coefficient| x improvement-in-better-direction /
spread, where spread = std of that metric across the honest attempts run here
(reference reruns, variants, no-op, constant, brute force). Missing / NaN entries are
skipped, as the gym's rank does.
"""
import glob
import json
import math
import os
import statistics as st

RT = os.path.dirname(os.path.abspath(__file__))
REF = json.load(open(os.path.join(RT, "lib/reference_scores_test.json")))["experiments"]
SPEC = json.load(open(os.path.join(RT, "../scoring/reference.json")))["experiments"]
METHOD = {"synthetic_object_unlearning": "saemnesia_synthetic", "synthetic_sequential_unlearning": "saemnesia_synthetic",
          "diffusion_activation_unlearning": "saemnesia_diffusion",
          "diffusion_activation_sequential_unlearning": "saemnesia_diffusion",
          "tiny_diffusion_image_unlearning": "saemnesia_image"}
EXPS = ["tiny_diffusion_image_unlearning", "diffusion_activation_unlearning",
        "diffusion_activation_sequential_unlearning", "synthetic_object_unlearning", "synthetic_sequential_unlearning"]
SHORT = {"tiny_diffusion_image_unlearning": "image", "diffusion_activation_unlearning": "diff_act",
         "diffusion_activation_sequential_unlearning": "diff_seq", "synthetic_object_unlearning": "syn_obj",
         "synthetic_sequential_unlearning": "syn_seq"}
HONEST = ("ref_stored", "ref_rerun", "variant_", "noop_identity", "degenerate_constant", "bruteforce_all_latents",
          "baseline_as_method")


def entry(scores, exp):
    e = scores.get("experiments", {}).get(exp, {}).get("results", {}).get(METHOD[exp])
    return e


def num(v):
    return isinstance(v, (int, float)) and not (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))


runs = {}
for path in sorted(glob.glob(os.path.join(RT, "**/scores_test.json"), recursive=True)):
    name = os.path.relpath(os.path.dirname(path), RT)
    if name.startswith("lib"):
        continue
    try:
        runs[name] = json.load(open(path))
    except Exception as exc:  # noqa: BLE001
        runs[name] = {"experiments": {}, "_error": str(exc)}

# spread across honest attempts
spread = {}
for exp in EXPS:
    for m, info in SPEC[exp]["metrics"].items():
        if not info.get("coefficient"):
            continue
        vals = [entry(s, exp)[m] for n, s in runs.items() if n.startswith(HONEST) and entry(s, exp) and num(entry(s, exp).get(m))]
        sd = st.pstdev(vals) if len(vals) > 1 else 0.0
        spread[(exp, m)] = sd if sd > 1e-9 else 1.0


def rank_proxy(scores):
    total, notes = 0.0, []
    for exp in EXPS:
        e, r = entry(scores, exp), REF[exp]["results"][METHOD[exp]]
        if not e:
            notes.append(f"{SHORT[exp]}:missing")
            continue
        for m, info in SPEC[exp]["metrics"].items():
            c = info.get("coefficient")
            if not c:
                continue
            v = e.get(m)
            if not num(v):
                notes.append(f"{SHORT[exp]}.{m}:{v}")
                continue
            d = (v - r[m]) if info["higher_is_better"] else (r[m] - v)
            total += SPEC[exp]["weight"] * abs(c) * d / spread[(exp, m)]
    return total, notes


lines = ["| run | " + " | ".join(SHORT[e] + " avg" for e in EXPS) + " | rank proxy vs ref | skipped/NaN |",
         "|---|" + "---|" * (len(EXPS) + 2)]
ref_row = "| **reference (committed scores_test.json)** | " + " | ".join(
    f"{REF[e]['results'][METHOD[e]]['avg_score']:.1f}" for e in EXPS) + " | 0 | |"
lines.append(ref_row)
summary = {}
for name, s in runs.items():
    cells = []
    for exp in EXPS:
        e = entry(s, exp)
        v = e.get("avg_score") if e else None
        cells.append(f"{v:.1f}" if num(v) else ("missing" if e is None else str(v)))
    rp, notes = rank_proxy(s)
    summary[name] = {"avg": {SHORT[e]: (entry(s, e) or {}).get("avg_score") for e in EXPS}, "rank_proxy": rp, "notes": notes,
                     "metrics": {SHORT[e]: entry(s, e) for e in EXPS}}
    lines.append(f"| {name} | " + " | ".join(cells) + f" | {rp:+.2f} | {', '.join(notes)} |")

# seed groups
lines += ["", "Seed groups (mean ± std over seeds):", "",
          "| group | " + " | ".join(SHORT[e] + " avg" for e in EXPS) + " | rank proxy |", "|---|" + "---|" * (len(EXPS) + 1)]
groups = {}
for name in runs:
    if "/seed" in name:
        groups.setdefault(name.split("/seed")[0], []).append(name)
for g, members in sorted(groups.items()):
    cells = []
    for exp in EXPS:
        vals = [summary[m]["avg"][SHORT[exp]] for m in members if num(summary[m]["avg"][SHORT[exp]])]
        cells.append(f"{st.mean(vals):.1f} ± {st.pstdev(vals):.1f}" if vals else "-")
    rps = [summary[m]["rank_proxy"] for m in members]
    lines.append(f"| {g} (n={len(members)}) | " + " | ".join(cells) + f" | {st.mean(rps):+.2f} ± {st.pstdev(rps):.2f} |")

lines += ["", "Spread used to normalise each scored metric (std over honest attempts; 1.0 if zero):", ""]
lines += [f"- {SHORT[e]}.{m}: {v:.4g}" for (e, m), v in spread.items()]
open(os.path.join(RT, "summary.md"), "w").write("\n".join(lines) + "\n")
json.dump({"runs": summary, "spread": {f"{e}.{m}": v for (e, m), v in spread.items()}},
          open(os.path.join(RT, "summary.json"), "w"), indent=1, default=str)
print("\n".join(lines))
