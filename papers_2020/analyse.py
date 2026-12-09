"""2020 papers test, step 2: are Nakane 2020, Specht 2021 and Mok 2020 novel compared with 100 control papers from
the same year that share a MeSH major topic with them, scored the same way?

For each target and text version v (abs = title + abstract, ft = full text):
  pool        PubMed papers from 2018-2019 sharing a MeSH major topic with the target (data/peers.jsonl), plus the
              kept references of the target and of its controls (data/controls.jsonl); only papers with a version-v
              problem and approach sentence.
  scored      the target and its version-v controls.
  neighbours  pool papers strictly earlier than the scored paper (PubMed dates; common.before), minus the paper
              itself and papers sharing a head author with it (last author; in ft also the JATS corresponding authors).
  N_P, N_A    geometric mean of the problem / approach distances to the 20 nearest neighbours by problem distance.
  percentile  share of the controls with a smaller N_P / N_A.
  thresholds  q-th percentile (q = 50, 80) of the controls' N_P / N_A.
  novel       N_P > T_P, or (N_P < T_P and N_A > T_A); ties count as not novel.

    python analyse.py   # -> out/scores.csv (every scored paper), out/neighbours.csv (their 20 nearest)
"""
import csv, json
from pathlib import Path
import numpy as np
from common import before

HERE = Path(__file__).resolve().parent
D, OUT = HERE / "data", HERE / "out"; OUT.mkdir(exist_ok=True)
K = 20
Z = np.load(D / "vectors.npz")
vid = {i: n for n, i in enumerate(Z["ids"].tolist())}
VP, VA = Z["problem"].astype(np.float32), Z["approach"].astype(np.float32)
R = {json.loads(l)["pmid"]: json.loads(l) for l in open(D / "records.jsonl")}
T = json.load(open(D / "targets.json"))
P = {x["target"]: x for x in map(json.loads, open(D / "peers.jsonl"))}
C = [json.loads(l) for l in open(D / "controls.jsonl")]


def heads(pm, v):
    """Head authors as surname_initial keys: the last author, plus (full text) the JATS corresponding authors
    (head_keys_ft in data/records.jsonl, made by prepare.py)."""
    return set(R[pm]["head_keys_ft"] if v == "ft" else R[pm]["author_keys"][-1:])


gm = lambda x: float(np.exp(np.log(np.maximum(x, 1e-12)).mean()))


def pool(k, v):
    cs = [c for c in C if c["target"] == k and c[f"{v}_control"]]
    corpus = set(P[k]["mesh"]) | set(P[k]["refs"]) | {p for c in cs for p in c["refs"]}
    return cs, sorted(p for p in corpus if f"{v}:{p}" in vid)


_HC = {}
def _heads(p, v):
    if (p, v) not in _HC:
        _HC[(p, v)] = heads(p, v)
    return _HC[(p, v)]


def peers(pm, v, corpus):  # pool papers strictly earlier than pm, not pm itself, sharing no head author with it
    hk = _heads(pm, v)
    me = R[pm]["date"]
    return [p for p in corpus if p != pm and before(R[p]["date"], me) and not (hk & _heads(p, v))]


def gscore(qp, qa, ok, v):
    idx = [vid[f"{v}:{p}"] for p in ok]
    dp, da = np.linalg.norm(VP[idx] - qp, axis=1), np.linalg.norm(VA[idx] - qa, axis=1)
    nb = np.argpartition(dp, K)[:K]
    nbs = sorted(((ok[j], float(dp[j]), float(da[j])) for j in nb), key=lambda t: t[1])  # nearest first
    return gm(dp[nb]), gm(da[nb]), nbs


def controls(k, v):
    cs, corpus = pool(k, v)
    out = {}
    for c in cs:
        i = vid.get(f"{v}:{c['pmid']}")
        if i is None:
            continue
        ok = peers(c["pmid"], v, corpus)
        if len(ok) < K:
            continue
        out[c["pmid"]] = gscore(VP[i], VA[i], ok, v)
    return cs, corpus, out


def summarise(mp, ma, ctl):
    cp = np.array([s[0] for s in ctl.values()]); ca = np.array([s[1] for s in ctl.values()])
    r = {"N_P": round(mp, 4), "N_A": round(ma, 4), "p_P": round(100 * float(np.mean(cp < mp)), 1),
         "p_A": round(100 * float(np.mean(ca < ma)), 1)}
    for q in (50, 80):
        tp, ta = np.percentile(cp, q), np.percentile(ca, q)
        lab = "problem novelty" if mp > tp else ("approach novelty" if (mp < tp and ma > ta) else "not novel")
        r |= {f"T_P_q{q}": round(float(tp), 4), f"T_A_q{q}": round(float(ta), 4), f"label_q{q}": lab,
              f"cohort_novel_pct_q{q}": round(100 * float(np.mean((cp > tp) | ((cp < tp) & (ca > ta)))), 1)}
    return r


if __name__ == "__main__":  # (../blind_test/cholera_edit.py imports the data and functions above without running this)
    rows, nbrows = [], []
    for k in ("nakane", "specht", "mok"):
        for v in ("abs", "ft"):
            cs, corpus, ctl = controls(k, v)
            pm = T[k]["pmid"]; i = vid.get(f"{v}:{pm}")
            scored = dict(ctl)  # controls, plus the target paper if it has sentences in this version
            if i is not None:
                scored[pm] = gscore(VP[i], VA[i], peers(pm, v, corpus), v)
            for p, (mp, ma, nbs) in scored.items():
                role = "target" if p == pm else "control"
                rows.append({"target": k, "version": v, "role": role, "pmid": p, "pool": len(corpus),
                             "n_controls": len(ctl)} | summarise(mp, ma, ctl))
                nbrows += [{"target": k, "version": v, "role": role, "pmid": p, "rank": r + 1, "neighbour": q,
                            "problem_distance": round(dq, 4), "approach_distance": round(da_, 4)}
                           for r, (q, dq, da_) in enumerate(nbs)]
    for name, rs in (("scores.csv", rows), ("neighbours.csv", nbrows)):
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
    for r in rows:
        if r["role"] == "target":
            print(r["target"], r["version"], "pool", r["pool"], "| N_P", r["N_P"], "p_P", r["p_P"], "| N_A", r["N_A"],
                  "p_A", r["p_A"], "|", r["label_q50"], "/", r["label_q80"])
