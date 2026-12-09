"""2020 papers test, data preparation -> data/. Included for reference: its inputs (the original project's
near_future/data, including the PMC full texts) are not part of this package, and its paths refer to the original
project layout. Its outputs are provided with the data download.

The original data also covered a fourth paper (Yip 2020), which is not part of the study; its rows are left out.
No other paper's pool, controls or scores depend on it.

  targets.json       the three target papers (Nakane, Specht, Mok)
  peers.jsonl        per target: PubMed MeSH peers 2018-2019 (mesh) and kept references (refs)
  controls.jsonl     per target: the drawn controls (abs_control / ft_control) and their kept references (refs)
  records.jsonl      PubMed record (title, abstract, journal, date, pubtype, author_keys, pmcid, majr) of every PMID in
                     the three files above, plus head_keys_ft: the last author and the JATS corresponding authors of
                     the PMC full text (an author flagged corresp, or whose surname is in author notes mentioning
                     "correspond"); the last author only when there is no full text.
  extractions.jsonl  the DeepSeek problem / approach sentences of those PMIDs (abs: title + abstract, ft: full text)
  vectors.npz        their tsAspire-biomed vectors (as embed.py makes them)

    python prepare.py   # -> data/
"""
import gzip, json
from pathlib import Path
import numpy as np
from common import norm

HERE = Path(__file__).resolve().parent
SRC = Path.home() / "method_nov/biomed_novelty_2/near_future/data"
D = HERE / "data"; D.mkdir(exist_ok=True)
KEEP = ("nakane", "specht", "mok")

T = {k: t for k, t in json.load(open(SRC / "targets.json")).items() if k in KEEP}
json.dump(T, open(D / "targets.json", "w"), indent=1)
pmids = {t["pmid"] for t in T.values()}
for name, ids in (("peers.jsonl", lambda x: x["mesh"] + x["refs"]), ("controls.jsonl", lambda x: [x["pmid"]] + x["refs"])):
    with open(D / name, "w") as f:
        for line in open(SRC / name):
            x = json.loads(line)
            if x["target"] in KEEP:
                f.write(line)
                pmids |= set(ids(x))

R = {json.loads(l)["pmid"]: json.loads(l) for l in open(SRC / "records.jsonl")}  # later lines replace earlier ones
FT = {}
for x in map(json.loads, gzip.open(SRC / "fulltext.jsonl.gz", "rt")):
    if x["status"] == "ok" and x["pmid"] in pmids:
        FT[x["pmid"]] = x


def head_keys_ft(pm):
    """last author + JATS corresponding authors, as surname_initial keys."""
    ks = set(R[pm]["author_keys"][-1:])
    if pm in FT:
        notes = norm(FT[pm].get("author_notes"))
        for a in FT[pm]["authors"]:
            sur = norm(a.get("surname"))
            if sur and (a.get("corresp") or ("correspond" in notes and sur in notes)):
                ks.add(f"{sur}_{norm(a.get('given'))[:1]}")
    return sorted(ks)


with open(D / "records.jsonl", "w") as f:
    for pm in sorted(pmids & R.keys()):
        f.write(json.dumps(R[pm] | {"head_keys_ft": head_keys_ft(pm)}, ensure_ascii=False) + "\n")

with open(D / "extractions.jsonl", "w") as f:
    for line in open(SRC / "extractions.jsonl"):
        if json.loads(line)["id"].split(":", 1)[1] in pmids:
            f.write(line)

Z = np.load(SRC / "vectors.npz")
keep = np.array([i.split(":", 1)[1] in pmids for i in Z["ids"].tolist()])
np.savez(D / "vectors.npz", ids=Z["ids"][keep], problem=Z["problem"][keep], approach=Z["approach"][keep])
print(len(T), "targets;", len(pmids), "PMIDs;", len(pmids & R.keys()), "records;", len(FT), "full texts;",
      int(keep.sum()), "vectors")
