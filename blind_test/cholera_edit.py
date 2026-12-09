"""Blind-test case 5 (PMID 32176708): how far naming the adjuvant in the problem sentence moves the problem distance.

The full-text problem sentence is encoded as extracted and with "such as the cholera toxin B subunit" added after
"in the absence of an adjuvant", and scored against Mok's full-text pool with the filters and k = 20 of
../papers_2020/analyse.py (approach vector unchanged). For each version: N_P, its percentile among Mok's full-text
controls, and how many of the 20 nearest neighbours mention cholera (and ETEC: "ETEC" or "enterotoxigenic") in their
title or problem sentence.

    python cholera_edit.py
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "papers_2020"))
import analyse as A  # noqa: E402  (loads the 2020 data and scoring functions; does not run the analysis)
from common import _encode  # noqa: E402

PM, V = "32176708", "ft"
X = {}
for d in map(json.loads, open(A.D / "extractions.jsonl")):
    if "response" in d:
        X.setdefault(d["id"], {})[d["field"]] = d["response"].strip()
text = lambda p: (A.R[p]["title"] + X[f"{V}:{p}"]["problem"]).lower()
cholera = lambda p: "cholera" in text(p)
etec = lambda p: "etec" in text(p) or "enterotoxigenic" in text(p)

cs, corpus, ctl = A.controls("mok", V)
cp = np.array([s[0] for s in ctl.values()])  # N_P of Mok's full-text controls
print("pool:", len(corpus), "papers,", sum(map(cholera, corpus)), "mention cholera (title or problem)")
orig = X[f"{V}:{PM}"]["problem"]
edit = orig.replace("in the absence of an adjuvant", "in the absence of an adjuvant such as the cholera toxin B subunit")
ok, qa = A.peers(PM, V, corpus), A.VA[A.vid[f"{V}:{PM}"]]
for name, q in zip(("original", "edited"), _encode([orig, edit])):
    mp, ma, nbs = A.gscore(q, qa, ok, V)
    print(f"{name:<9} N_P {mp:.2f} | percentile {100 * np.mean(cp < mp):.0f} | among the 20 nearest: cholera",
          sum(cholera(p) for p, _, _ in nbs), "ETEC", sum(etec(p) for p, _, _ in nbs))
print("original:", orig)
print("edited:  ", edit)
