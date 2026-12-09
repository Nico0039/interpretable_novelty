"""Shared helpers for the Nobel test: the six laureates (LAUREATES), name and date helpers (norm, before), and the
sentence encoder (_encode: tsAspire-biomed, allenai/aspire-contextualsentence-singlem-biomed).
"""

import re
import unicodedata

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "allenai/aspire-contextualsentence-singlem-biomed"
REVISION = "4d352519eb27077c4ee3df48c5c26509e785acaa"  # Hugging Face commit of the model used

# The six Nobel laureates: key -> (PubMed author name, prize year, category)
LAUREATES = {"cech": ("Cech TR", 1989, "Chemistry"), "krebs": ("Krebs EG", 1992, "Medicine"),
             "wieschaus": ("Wieschaus E", 1995, "Medicine"), "prusiner": ("Prusiner SB", 1997, "Medicine"),
             "blobel": ("Blobel G", 1999, "Medicine"), "kandel": ("Kandel ER", 2000, "Medicine")}


def norm(s):
    """Name -> lowercase a-z only ("Günter" -> "gunter"): NFKD splits "ü" into "u" + an accent mark, the ASCII
    encoding drops the mark, the regex drops non-letters."""
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower())


def before(a, b):
    """a strictly before b, for [y, m, d] with 0 = unknown. If required criterion does not exist, default to false"""
    if a[0] != b[0]:
        return 0 < a[0] < b[0]
    if not (a[1] and b[1]):
        return False
    if a[1] != b[1]:
        return a[1] < b[1]
    return bool(a[2] and b[2] and a[2] < b[2])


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
