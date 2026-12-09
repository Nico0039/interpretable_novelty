"""Nobel test, step 2: papers by six Nobel laureates (Cech, Krebs, Wieschaus, Prusiner, Blobel, Kandel; 1970-1995) vs the
corpus, all from DeepSeek sentences on title + abstract.

Inputs (data/): vectors.npz (embed.py; tsAspire-biomed, L2 distances); works.jsonl (laureate papers); refs.jsonl (their
kept OpenAlex references); records.jsonl (PubMed records of works and references: date, author keys, title);
corpus_abstracts.jsonl.gz (corpus papers: PMID, PubMed date, title); papers.jsonl.gz (corpus author keys, and PMC dates
for corpus papers without a PubMed date). Dates are [y, m, d] (0 = unknown). "Strictly before" as in common.before():
a same-year paper counts only when both months are known and earlier, or same month with both days known and earlier.

Baseline (every corpus paper 1970-1995): candidates = corpus papers strictly before it, minus papers whose last or
corresponding author (head_keys) is also one of its own.
Laureate papers: candidates = corpus papers strictly before it + its kept references strictly before it (a reference
already in the corpus is used once), minus the paper itself, corpus papers whose last or corresponding author is the
laureate or the paper's last author, and references whose last author is one of those two. (References with the
laureate as any author were already removed when they were collected.)
The 20 nearest candidates by problem distance; mean_problem / mean_approach = geometric mean exp(mean(log d)) of the
problem / approach distances to those 20. Papers with fewer than 20 candidates get no value.
"main" uses corpus papers + references; "corpus_only" the same without the references.
Novel rule, per year Y and q in (50, 80): T_problem / T_approach = q-th percentile over the corpus papers of year Y that
are not by any of the six laureates. Problem-novel: mean_problem > T_problem; approach-novel: mean_problem < T_problem
and mean_approach > T_approach; novel: either (ties not novel). Laureate papers vs those corpus papers: two-sided
Fisher exact test, pooled and per laureate.

    python analyse.py   # -> out/baseline.csv, out/laureate_works.csv, out/summary.csv
"""
import csv, gzip, json
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact
from common import LAUREATES, before, norm

HERE = Path(__file__).resolve().parent
D, OUT = HERE / "data", HERE / "out"; OUT.mkdir(exist_ok=True)
K, QS = 20, (50, 80)

Z = np.load(D / "vectors.npz")
vid = {i: n for n, i in enumerate(Z["ids"].tolist())}
VP, VA = Z["problem"].astype(np.float32), Z["approach"].astype(np.float32)
R = {json.loads(l)["pmid"]: json.loads(l) for l in open(D / "records.jsonl")}
works = [json.loads(l) for l in open(D / "works.jsonl")]
refs = {json.loads(l)["pmid"]: json.loads(l) for l in open(D / "refs.jsonl")}
lkey = {lk: norm(n.split()[0]) + "_" + norm(n.split()[1])[:1] for lk, (n, *_) in LAUREATES.items()}
work_pmids = {w["pmid"] for w in works}

# ---- corpus
PP = {d["pmcid"]: d for d in map(json.loads, gzip.open(D / "papers.jsonl.gz", "rt"))}
C = []
for c in map(json.loads, gzip.open(D / "corpus_abstracts.jsonl.gz", "rt")):
    i = "pmc:" + c["pmcid"]
    if i not in vid:
        continue
    p = PP.get(c["pmcid"], {})
    dt = c.get("pubmed_date") or [p.get("year", 0), p.get("month", 0), p.get("day", 0)]
    if not dt[0]:
        dt = [p.get("year", 0), p.get("month", 0), p.get("day", 0)]
    C.append({"id": i, "pmid": str(c.get("pmid") or ""), "date": dt, "title": c["title"],
              "all_keys": set(p.get("all_keys", [])), "head_keys": p.get("head_keys", [])})
C = [c for c in C if 1970 <= c["date"][0] <= 1995]
ci = np.array([vid[c["id"]] for c in C])
CP, CA = VP[ci], VA[ci]
Y = np.array([c["date"][0] for c in C]); M = np.array([c["date"][1] for c in C]); Dd = np.array([c["date"][2] for c in C])
key_idx = {}
for n, c in enumerate(C):
    for a in c["head_keys"]:  # author -> corpus papers where that author is last or corresponding author
        key_idx.setdefault(a, []).append(n)
corpus_pmid = {c["pmid"]: n for n, c in enumerate(C) if c["pmid"]}
laur_auth = np.array([bool(c["all_keys"] & set(lkey.values())) or c["pmid"] in work_pmids for c in C])
print(f"corpus: {len(C)} abstracts 1970-1995; laureate-authored {laur_auth.sum()}", flush=True)


def before_mask(y, m, d):
    """corpus papers strictly before (y, m, d)."""
    same = (Y == y) & (m > 0) & (M > 0) & ((M < m) | ((M == m) & (d > 0) & (Dd > 0) & (Dd < d)))
    return ((Y > 0) & (Y < y)) | same


def l2(q, X):
    return np.sqrt(np.maximum((X ** 2).sum(1) - 2 * X @ q + (q ** 2).sum(), 0))


def knn(dp, da):
    """mean problem / approach distance over the K nearest by problem among finite dp; None if < K."""
    ok = np.isfinite(dp)
    if ok.sum() < K:
        return None
    nb = np.argpartition(dp, K)[:K]
    gm = lambda x: float(np.exp(np.log(np.maximum(x, 1e-12)).mean()))
    return gm(dp[nb]), gm(da[nb]), nb


# ---- baseline
base = np.full((len(C), 2), np.nan); n_peers = np.zeros(len(C), int)
for y in range(1970, 1996):
    t_all = np.where(Y == y)[0]
    for s in range(0, len(t_all), 1000):
        t = t_all[s:s + 1000]
        Dp = np.sqrt(np.maximum((CP[t] ** 2).sum(1)[:, None] + (CP ** 2).sum(1)[None] - 2 * CP[t] @ CP.T, 0))
        Da = np.sqrt(np.maximum((CA[t] ** 2).sum(1)[:, None] + (CA ** 2).sum(1)[None] - 2 * CA[t] @ CA.T, 0))
        for r, i in enumerate(t):
            ok = before_mask(*C[i]["date"])
            for a in C[i]["head_keys"]:
                ok[key_idx.get(a, [])] = False
            ok[i] = False
            dp = np.where(ok, Dp[r], np.inf); n_peers[i] = ok.sum()
            x = knn(dp, Da[r])
            if x:
                base[i] = x[:2]
    print(y, len(t_all), "papers;", int(np.isfinite(base[t_all, 0]).sum()), "with >= 20 peers", flush=True)

thr = {}  # (year, q) -> (T_problem, T_approach)
for y in range(1970, 1996):
    s = (Y == y) & ~laur_auth & np.isfinite(base[:, 0])
    if s.sum():
        for q in QS:
            thr[(y, q)] = (float(np.percentile(base[s, 0], q)), float(np.percentile(base[s, 1], q)))


def label(y, p, a, q):
    """Functionally similar to  ../hhmi/novel_share.py (lines 29-31) ."""
    if (y, q) not in thr or p is None or np.isnan(p):
        return None
    tp, ta = thr[(y, q)]
    return {"problem": p > tp, "approach": p < tp and a > ta}


with open(OUT / "baseline.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "pmid", "year", "laureate_authored", "n_peers", "mean_problem", "mean_approach",
                                   *(f"novel_q{q}" for q in QS), "title"])
    for n, c in enumerate(C):
        ls = [label(c["date"][0], base[n, 0], base[n, 1], q) for q in QS]
        w.writerow([c["id"], c["pmid"], c["date"][0], bool(laur_auth[n]), n_peers[n], *np.round(base[n], 4),
                    *("" if l is None else l["problem"] or l["approach"] for l in ls), c["title"]])

# ---- laureate works
rows = []
for wk in works:
    pm = wk["pmid"]; r = R[pm]; y, m, d = r["date"]
    q = vid["pm:" + pm]; qp, qa = VP[q], VA[q]
    excl = {lkey[wk["laureate"]]} | ({r["author_keys"][-1]} if r["author_keys"] else set())
    ok = before_mask(y, m, d)
    for a in excl:
        ok[key_idx.get(a, [])] = False
    if pm in corpus_pmid:
        ok[corpus_pmid[pm]] = False
    ref = [p for p in refs[pm]["kept"] if p not in corpus_pmid and "pm:" + p in vid and before(R[p]["date"], r["date"])
           and not (set(R[p]["author_keys"][-1:]) & excl)]  # references: only their last author is checked (no corresponding-author data)
    rp = VP[[vid["pm:" + p] for p in ref]] if ref else np.zeros((0, VP.shape[1]), np.float32)
    ra = VA[[vid["pm:" + p] for p in ref]] if ref else np.zeros((0, VA.shape[1]), np.float32)
    dpc, dac = np.where(ok, l2(qp, CP), np.inf), l2(qa, CA)
    row = {"laureate": wk["laureate"], "pmid": pm, "year": y, "month": m, "day": d, "in_corpus": pm in corpus_pmid,
           "n_corpus_peers": int(ok.sum()), "n_refs_kept": len(refs[pm]["kept"]), "n_ref_peers": len(ref)}
    for v, (dp, da) in {"main": (np.concatenate([dpc, l2(qp, rp)]), np.concatenate([dac, l2(qa, ra)])),
                        "corpus_only": (dpc, dac)}.items():
        x = knn(dp, da)
        row[f"{v}_mean_problem"], row[f"{v}_mean_approach"] = (round(x[0], 4), round(x[1], 4)) if x else (None, None)
        if v == "main":
            row["refs_in_top20"] = int((x[2] >= len(C)).sum()) if x else None
        for qq in QS:
            l = label(y, *(x[:2] if x else (None, None)), qq)
            for t in ("problem", "approach"):
                row[f"{v}_q{qq}_{t}"] = None if l is None else l[t]
            row[f"{v}_q{qq}_novel"] = None if l is None else (l["problem"] or l["approach"])
    row["title"] = r["title"]
    rows.append(row)
with open(OUT / "laureate_works.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ---- summary
summ = []
for v in ("main", "corpus_only"):
    for q in QS:
        bq = [label(C[n]["date"][0], base[n, 0], base[n, 1], q) for n in range(len(C)) if not laur_auth[n]]
        bq = [l for l in bq if l is not None]
        bn = {"novel": sum(l["problem"] or l["approach"] for l in bq), "problem": sum(l["problem"] for l in bq),
              "approach": sum(l["approach"] for l in bq)}
        for g in list(LAUREATES) + ["all"]:
            s = [r for r in rows if (g == "all" or r["laureate"] == g) and r[f"{v}_q{q}_novel"] is not None]
            o = {"variant": v, "q": q, "group": g, "n_works": sum(g == "all" or r["laureate"] == g for r in rows), "n_scored": len(s)}
            for t in ("novel", "problem", "approach"):
                k = sum(r[f"{v}_q{q}_{t}"] for r in s)
                o[f"{t}"] = k; o[f"{t}_pct"] = round(100 * k / len(s), 1) if s else None
                o[f"p_{t}_vs_corpus"] = float(f"{fisher_exact([[k, len(s) - k], [bn[t], len(bq) - bn[t]]])[1]:.3g}") if s else None
            summ.append(o)
        summ.append({"variant": v, "q": q, "group": "corpus", "n_works": len(bq), "n_scored": len(bq),
                     **{x: y for t in ("novel", "problem", "approach") for x, y in ((t, bn[t]), (f"{t}_pct", round(100 * bn[t] / len(bq), 1)))}})
with open(OUT / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(c for r in summ for c in r))); w.writeheader(); w.writerows(summ)
for o in summ:
    print(f"{o['variant']:<11} q{o['q']} {o['group']:<9} n {o['n_scored']:>5}/{o['n_works']:<5} novel {o['novel_pct']}% "
          f"(p {o.get('p_novel_vs_corpus')}) | via problem {o['problem_pct']}% (p {o.get('p_problem_vs_corpus')}) "
          f"| via approach {o['approach_pct']}% (p {o.get('p_approach_vs_corpus')})")
print("works with references among their 20 nearest (main):", sum(bool(r["refs_in_top20"]) for r in rows),
      "/", len(rows), "; mean refs in top 20:", round(np.mean([r["refs_in_top20"] for r in rows if r["refs_in_top20"] is not None]), 2))
