"""Shared helpers: load the DeepSeek problem / approach sentences (data/extract/) and embed them with
tsAspire-biomed (allenai/aspire-contextualsentence-singlem-biomed), caching the vectors in cache/<field>.npz.
"""

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "data/extract"
# DeepSeek problem / approach sentences, 1970-1989 and 1990-1995 corpus
FILES = {"problem": [RESULTS / "problems_deepseek_1970_1989.jsonl", RESULTS / "problems_deepseek.jsonl"],
         "approach": [RESULTS / "approaches_deepseek_1970_1989.jsonl", RESULTS / "approaches_deepseek.jsonl"]}
MODEL = "allenai/aspire-contextualsentence-singlem-biomed"
REVISION = "4d352519eb27077c4ee3df48c5c26509e785acaa"  # Hugging Face commit of the model used
CACHE = HERE / "cache"


def load_records(files=None):
    """{(venue, id): {venue, id, title, date, problem, approach}} from the extraction files (default: FILES)."""
    if files is None:
        files = FILES
    recs = {}
    for field, paths in files.items():  # field = "problem" or "approach"
        for path in paths:
            if not path.exists():
                continue
            for line in open(path):
                d = json.loads(line)
                if "error" in d:
                    continue
                key = (d["venue"], d["id"])
                # one entry per paper; its problem and approach sentences are added to the same dict
                r = recs.setdefault(key, {k: d[k] for k in ("venue", "id", "title", "date")})
                r[field] = d["response"].strip()
    return recs


@torch.no_grad()
def _encode(texts, batch_size=32):
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    out = []
    for i in range(0, len(texts), batch_size):
        b = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=512,
                return_tensors="pt", return_special_tokens_mask=True)
        # Mean over the sentence's own tokens (no [CLS]/[SEP]/padding), as tsAspire builds sentence vectors.
        mask = (b.pop("special_tokens_mask") == 0) & (b["attention_mask"] == 1)
        h = model(**{k: v.to(dev) for k, v in b.items()}).last_hidden_state.cpu()
        m = mask.unsqueeze(-1).float()
        out.append((h * m).sum(1) / m.sum(1).clamp(min=1))
    return torch.cat(out).numpy().astype(np.float32)


def embeddings(recs, field):
    """Vectors for `field` of every record that has it, cached in cache/<field>.npz. Returns {key: vec}."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{field}.npz"
    cached = {}
    if path.exists():
        z = np.load(path, allow_pickle=False)
        cached = {(v, i): (t, e) for v, i, t, e in zip(z["venue"], z["id"], z["text"], z["emb"])}
    need = [k for k, r in recs.items() if field in r and (k not in cached or cached[k][0] != r[field])]
    if need:
        print(f"embedding {len(need)} {field} texts", flush=True)
        for k, e in zip(need, _encode([recs[k][field] for k in need])):
            cached[k] = (recs[k][field], e)
        keys = list(cached)
        np.savez(path, venue=np.array([k[0] for k in keys]), id=np.array([k[1] for k in keys]),
                 text=np.array([cached[k][0] for k in keys]), emb=np.stack([cached[k][1] for k in keys]))
    return {k: cached[k][1] for k in recs if field in recs[k]}
