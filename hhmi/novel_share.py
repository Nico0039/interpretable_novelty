"""HHMI test, step 2: novel labels and the share of novel papers by group, from out/knn_hhmi.csv (knn_hhmi.py).

For each year, T_problem / T_approach = the q-th percentile of mean_problem / mean_approach over all 1990-1995 corpus
papers of that year. A paper is
  problem-novel   mean_problem > T_problem
  approach-novel  mean_problem < T_problem and mean_approach > T_approach
  novel           either of the two (ties count as not novel)
q = 50 is the median rule; q = 80 = top 20%. Investigator and other-HHMI papers are each compared with the rest:
two-sided Fisher exact test on flagged / not flagged, for novel, problem-novel and approach-novel.

    python novel_share.py          # q = 50 -> out/novel_share.csv, out/novel_labels.csv
    python novel_share.py --q 80   #           out/novel_share_q80.csv, out/novel_labels_q80.csv
"""
import argparse, csv
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--q", type=float, default=50); Q = ap.parse_args().q
SUF = "" if Q == 50 else f"_q{Q:g}"
R = list(csv.DictReader(open(HERE / "out/knn_hhmi.csv")))
for y in {r["year"] for r in R}:
    s = [r for r in R if r["year"] == y]
    mp, ma = np.percentile([float(r["mean_problem"]) for r in s], Q), np.percentile([float(r["mean_approach"]) for r in s], Q)
    for r in s:
        p, a = float(r["mean_problem"]), float(r["mean_approach"])
        r["threshold_problem_year"], r["threshold_approach_year"] = round(float(mp), 4), round(float(ma), 4)
        r["novel_problem"] = p > mp
        r["novel_approach"] = p < mp and a > ma
        r["novel"] = r["novel_problem"] or r["novel_approach"]

with open(HERE / f"out/novel_labels{SUF}.csv", "w", newline="") as f:
    cols = ["pmcid", "year", "group", "mean_problem", "mean_approach", "threshold_problem_year", "threshold_approach_year",
            "novel_problem", "novel_approach", "novel", "title"]
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(R)

rows = []
for g in ("investigator", "hhmi_other", "rest", "all"):
    s = R if g == "all" else [r for r in R if r["group"] == g]
    n, nv, npb, nap = len(s), sum(r["novel"] for r in s), sum(r["novel_problem"] for r in s), sum(r["novel_approach"] for r in s)
    rows.append({"group": g, "n": n, "novel": nv, "novel_pct": round(100 * nv / n, 1),
                 "via_problem": npb, "via_problem_pct": round(100 * npb / n, 1),
                 "via_approach": nap, "via_approach_pct": round(100 * nap / n, 1)})
for g in ("investigator", "hhmi_other"):
    for tag, key in (("novel", "novel"), ("via_problem", "novel_problem"), ("via_approach", "novel_approach")):
        s, rest = [r for r in R if r["group"] == g], [r for r in R if r["group"] == "rest"]
        t = [[sum(r[key] for r in s), sum(not r[key] for r in s)], [sum(r[key] for r in rest), sum(not r[key] for r in rest)]]
        odds, p = fisher_exact(t)
        next(r for r in rows if r["group"] == g)[f"p_{tag}_vs_rest"] = float(f"{p:.3g}")
with open(HERE / f"out/novel_share{SUF}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(c for r in rows for c in r))); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
for y in sorted({r["year"] for r in R}):
    s = [r for r in R if r["year"] == y]; inv = [r for r in s if r["group"] == "investigator"]; rest = [r for r in s if r["group"] == "rest"]
    print(y, f"p{Q:g} P/A", s[0]["threshold_problem_year"], s[0]["threshold_approach_year"],
          f"| inv {sum(r['novel'] for r in inv)}/{len(inv)} ({100*np.mean([r['novel'] for r in inv]):.1f}%)",
          f"| rest {sum(r['novel'] for r in rest)}/{len(rest)} ({100*np.mean([r['novel'] for r in rest]):.1f}%)")
