"""Per-paper publication date, author keys and HHMI group for the corpus used by knn_hhmi.py -> data/papers.jsonl.gz.

Included for reference: its inputs (PMC metadata and parsed PMC XML, PubMed author lists, HHMI tags) are not part of
this package, and its paths refer to the original project layout. Its output, data/papers.jsonl.gz, is provided with
the data download.

Corpus = every 1970-1995 paper with a DeepSeek problem or approach sentence (knn_hhmi.py keeps those with both).

  date     parsed from the PMC citation string ("J Cell Biol. 1990 Jan 1;110(1):...")
           -> year, month (0 = unknown), day (0 = unknown). Seasons ("1990 Fall") count as year only.
  authors  JATS author list from the parsed PMC XML when it has one (with corresponding-author flags; a JATS author is
           also corresponding when author_notes mentions "correspond" and the surname), else the PubMed (MEDLINE)
           author list. PubMed has no corresponding-author flag.
  keys     an author key is normalised surname + first initial ("fuchs_e").
           head_keys = last author + corresponding authors; all_keys = every author.
  group    1990-1995 only, from the HHMI tags: investigator (Investigator group), hhmi_other (mentions HHMI or has an
           in-tenure Investigator as a co-author, but not Investigator group), rest.

    python prepare.py   # -> data/papers.jsonl.gz
"""
import csv, glob, gzip, json, re, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
BN = HERE.parent / "biomed_novelty"
MONTHS = {m: i for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}
DATE = re.compile(r"\.\s(\d{4})(?:\s([A-Z][a-z]{2})(?:[-/][A-Z][a-z]{2})?(?:\s(\d{1,2}))?)?[;:.]")


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def key(a):
    sur = norm(a.get("surname"))
    ini = norm(a.get("given"))[:1] or norm(a.get("initials"))[:1]
    return f"{sur}_{ini}" if sur else None


ids = {json.loads(l)["id"]: json.loads(l)["year"] for f in ("papers_1990_1995.jsonl", "papers_1970_1989.jsonl")
       for l in open(BN / "data" / f)}
extracted = set()
for f in glob.glob(str(BN / "data/extract/*_deepseek.jsonl")) + glob.glob(str(BN / "data/extract/*_deepseek_1970_1989.jsonl")):
    for l in open(f):
        d = json.loads(l)
        if "error" not in d:
            extracted.add(d["id"])
print(len(ids), "corpus papers;", len(extracted & set(ids)), "with an extraction")

dates = {}
for f in glob.glob(str(BN / "data/meta/part-*.tsv")) + glob.glob(str(BN / "data/meta_1970_1989/part-*.tsv")): # Gets date from the typical "Cite using ..."
    for r in csv.DictReader(open(f), delimiter="\t"):
        if r["pmcid"] not in ids:
            continue
        m = DATE.search(r["citation"])
        y, mo, d = int(r["year"]), 0, 0
        if m and int(m.group(1)) == y:
            mo = MONTHS.get(m.group(2) or "", 0)
            d = int(m.group(3)) if (mo and m.group(3)) else 0
        dates[r["pmcid"]] = (y, mo, d)

jats = {}
for f in glob.glob(str(BN / "data/fulltext/part-*.jsonl.gz")) + glob.glob(str(BN / "data/fulltext_1970_1989/part-*.jsonl.gz")): # Load JATS data which gives corresponding author info
    for l in gzip.open(f, "rt"):
        if '"pmcid"' not in l:
            continue
        d = json.loads(l)
        if d["pmcid"] not in ids or not d.get("authors"):
            continue
        notes = (d.get("author_notes") or "").lower()
        jats[d["pmcid"]] = [{"key": key(a), "corresp": bool(a.get("corresp")) or ("correspond" in notes and norm(a.get("surname")) in norm(notes))}
                            for a in d["authors"]]
pubmed = {}
for f in (BN / "data/pubmed_1990_1995.jsonl.gz", HERE / "data/pubmed_1970_1989.jsonl.gz"): # Load PubMed which is the fallback author info with no corresponding tag provided
    for l in gzip.open(f, "rt"):
        d = json.loads(l)
        if d["pmcid"] in ids and d.get("authors"):
            pubmed[d["pmcid"]] = [{"key": key(a), "corresp": False} for a in d["authors"]]

groups = {}
with gzip.open(BN / "data/index.tsv.gz", "rt", newline="") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        if r["pmcid"] in ids:
            groups[r["pmcid"]] = ("investigator" if r["is_investigator_group"] == "True" else
                                  "hhmi_other" if (r["hhmi_any"] == "True" or r["investigator_coauthor"] == "True") else "rest")

n = {"jats": 0, "pubmed": 0, "none": 0, "corresp": 0, "month": 0, "day": 0}
with gzip.open(HERE / "data/papers.jsonl.gz", "wt") as out:
    for pid in sorted(ids):
        if pid not in extracted:
            continue
        au, src = (jats[pid], "jats") if pid in jats else ((pubmed[pid], "pubmed") if pid in pubmed else ([], "none")) # Create key with JATS preferred over PubMed
        au = [a for a in au if a["key"]]
        heads = sorted({a["key"] for a in au if a["corresp"]} | ({au[-1]["key"]} if au else set()))
        y, mo, d = dates.get(pid, (int(ids[pid]), 0, 0))
        n[src] += 1; n["corresp"] += any(a["corresp"] for a in au); n["month"] += bool(mo); n["day"] += bool(d)
        out.write(json.dumps({"pmcid": pid, "year": y, "month": mo, "day": d, "author_source": src,
                              "all_keys": sorted({a["key"] for a in au}), "head_keys": heads,
                              "group": groups.get(pid, "")}) + "\n")
print(n)
