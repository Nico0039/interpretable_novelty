"""2020 papers test, step 1: tsAspire-biomed vectors (common._encode) for the problem / approach sentences in
data/extractions.jsonl (ids abs:<pmid> from title + abstract, ft:<pmid> from full text), for every id with both
sentences. Written to data/vectors.npz (ids, problem, approach), which analyse.py reads.

    python embed.py   # -> data/vectors.npz
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from common import _encode  # noqa: E402

X = {}
for d in map(json.loads, open(HERE / "data/extractions.jsonl")):
    if "error" not in d:
        X.setdefault(d["id"], {})[d["field"]] = d["response"].strip()
ids = sorted(i for i, v in X.items() if "problem" in v and "approach" in v)
import torch; print(len(ids), "ids with both fields; cuda:", torch.cuda.is_available(), flush=True)
P = _encode([X[i]["problem"] for i in ids], batch_size=128)
print("problem done", P.shape, flush=True)
A = _encode([X[i]["approach"] for i in ids], batch_size=128)
print("approach done", A.shape, flush=True)
np.savez(HERE / "data/vectors.npz", ids=np.array(ids), problem=P, approach=A)
