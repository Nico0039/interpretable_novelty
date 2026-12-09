"""HHMI test, step 1: distances from each 1990-1995 corpus paper to its 20 nearest earlier papers.

Corpus: every paper with both a problem and an approach sentence (common.load_records), 1970-1995. Vectors from
common.embeddings (tsAspire-biomed); distances are L2. Dates, author keys and HHMI groups: data/papers.jsonl.gz.

For each paper published in 1990-1995 (target), the candidate neighbours are the other corpus papers, minus
  - later papers: later years always; a same-year paper counts only if its month is known and earlier, or the same
    month with both days known and earlier (0 = unknown);
  - self-work: papers whose last or corresponding author (head_keys) is also a last or corresponding author of the target.
The 20 remaining candidates nearest by problem distance are the target's neighbours. Per target:
  problem_nn1, approach_nn1     problem / approach distance to the nearest neighbour
  mean_problem, mean_approach   geometric mean exp(mean(log d)) of the problem / approach distances to the 20
  n_valid_neighbours            number of candidates left after the filters

    python knn_hhmi.py   # -> out/knn_hhmi.csv (one row per target)
                         #    out/summary.csv (median mean_problem / mean_approach by group; Mann-Whitney p, investigator vs rest)
"""
import csv, gzip, json
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent
from common import embeddings, load_records  # noqa: E402

OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
K = 20
P = {d["pmcid"]: d for d in map(json.loads, gzip.open(HERE / "data/papers.jsonl.gz", "rt"))}
recs = {k: r for k, r in load_records().items()
        if "problem" in r and "approach" in r and int(r["date"][:4]) <= 1995 and k[1] in P}
keys = sorted(recs, key=lambda k: (P[k[1]]["year"], k[1]))
Ep, Ea = embeddings(recs, "problem"), embeddings(recs, "approach")
Xp = np.stack([Ep[k] for k in keys]).astype(np.float32); Xa = np.stack([Ea[k] for k in keys]).astype(np.float32)
pid = [k[1] for k in keys]
yr = np.array([P[p]["year"] for p in pid]); mo = np.array([P[p]["month"] for p in pid]); dy = np.array([P[p]["day"] for p in pid])
key_idx = {}
for i, p in enumerate(pid):
    for a in P[p]["head_keys"]:  # author -> papers where that author is last or corresponding author
        key_idx.setdefault(a, []).append(i)

n = len(keys)
res = {m: np.full(n, np.nan) for m in ("problem_nn1", "approach_nn1", "mean_problem", "mean_approach",
                                        "nn1", "n_valid")}
gm = lambda x: np.exp(np.log(np.maximum(x, 1e-12)).mean(1))
for y in range(1990, 1996):
    t = np.where(yr == y)[0]
    D = np.sqrt(np.maximum((Xp[t] ** 2).sum(1)[:, None] + (Xp ** 2).sum(1)[None] - 2 * Xp[t] @ Xp.T, 0))
    D[np.arange(len(t)), t] = np.inf
    after = yr[None, :] > y; same = yr[None, :] == y
    mt, dt, mn, dn = mo[t][:, None], dy[t][:, None], mo[None, :], dy[None, :]
    before_same = (mt > 0) & (mn > 0) & ((mn < mt) | ((mn == mt) & (dt > 0) & (dn > 0) & (dn < dt)))
    D[:, after[0]] = np.inf
    D[after | (same & ~before_same)] = np.inf
    for r, i in enumerate(t): # For each work of current interest, remove any candidate papers that share a last or corresponding author with it
        for a in P[pid[i]]["head_keys"]:
            idx = [j for j in key_idx.get(a, []) if j != i] 
            D[r, idx] = np.inf
    nb = np.argpartition(D, K, axis=1)[:, :K]
    dk = np.take_along_axis(D, nb, axis=1)
    o = np.argsort(dk, axis=1); nb = np.take_along_axis(nb, o, axis=1); dk = np.take_along_axis(dk, o, axis=1)
    da = np.linalg.norm(Xa[nb] - Xa[t][:, None, :], axis=2)
    for m, v in (("problem_nn1", dk[:, 0]), ("approach_nn1", da[:, 0]), ("mean_problem", gm(dk)), ("mean_approach", gm(da)),
                 ("nn1", nb[:, 0]), ("n_valid", np.isfinite(D).sum(1))):
        res[m][t] = v
    print(f"{y}: {len(t)} papers", flush=True)

T = np.where(yr >= 1990)[0]

MEAS = ("problem_nn1", "approach_nn1", "mean_problem", "mean_approach")
with open(OUT / "knn_hhmi.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pmcid", "year", "month", "day", "group", "author_source", "n_valid_neighbours", *MEAS,
                "nn1_pmcid", "nn1_title", "title"])
    for i in T:
        j = int(res["nn1"][i])
        w.writerow([pid[i], yr[i], mo[i], dy[i], P[pid[i]]["group"], P[pid[i]]["author_source"], int(res["n_valid"][i]),
                    *(round(float(res[m][i]), 4) for m in MEAS), pid[j], recs[keys[j]]["title"], recs[keys[i]]["title"]])
grp = np.array([P[pid[i]]["group"] for i in T])
rows = []
for m in ("mean_problem", "mean_approach"):
    x = res[m][T]; inv, oth, rest = x[grp == "investigator"], x[grp == "hhmi_other"], x[grp == "rest"]
    rows.append({"measure": f"geomean_{m[5:]}", "n_inv": len(inv), "n_hhmi_other": len(oth), "n_rest": len(rest),
                 "median_inv": round(float(np.median(inv)), 3), "median_hhmi_other": round(float(np.median(oth)), 3),
                 "median_rest": round(float(np.median(rest)), 3),
                 "p_mannwhitney_inv_vs_rest": float(f"{mannwhitneyu(inv, rest, alternative='two-sided')[1]:.3g}")})
with open(OUT / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
