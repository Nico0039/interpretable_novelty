"""Blind test: the annotator's labels (answers.csv) next to the model's, for the 12 papers in cases/.

The 12 are full-text controls of Mok 2020 in the 2020 papers test. Their scores are read from
../papers_2020/out/scores.csv (run ../papers_2020/analyse.py first; target mok, version ft):
  problem_pct, approach_pct   share of Mok's full-text controls with a smaller N_P / N_A
  model_problem               novel when N_P > T_P_q50 (above the controls' median), else not novel
  model_approach              novel when N_A > T_A_q50, else not novel
  annotator_*                 the annotator's answer: Abnormal = novel, Normal = not novel

    python results.py   # -> out/results.csv
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
S = {r["pmid"]: r for r in csv.DictReader(open(HERE.parent / "papers_2020/out/scores.csv"))
     if r["target"] == "mok" and r["version"] == "ft" and r["role"] == "control"}
label = lambda novel: "novel" if novel else "not novel"

rows = []
for a in csv.DictReader(open(HERE / "answers.csv")):
    s = S[a["pmid"]]
    r = {"case": a["case"], "pmid": a["pmid"]}
    for ax, n, t, p in (("problem", "N_P", "T_P_q50", "p_P"), ("approach", "N_A", "T_A_q50", "p_A")):
        r[f"{ax}_pct"] = s[p]
        r[f"model_{ax}"] = label(float(s[n]) > float(s[t]))
        r[f"annotator_{ax}"] = label(a[ax].strip().lower() == "abnormal")
        r[f"{ax}_agree"] = r[f"model_{ax}"] == r[f"annotator_{ax}"]
    rows.append(r | {"title": a["title"]})

with open(OUT / "results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
n = len(rows)
print("agreement: problem", sum(r["problem_agree"] for r in rows), "/", n,
      "| approach", sum(r["approach_agree"] for r in rows), "/", n,
      "| both", sum(r["problem_agree"] and r["approach_agree"] for r in rows), "/", n)
