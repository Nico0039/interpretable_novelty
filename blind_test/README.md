# Blind test

Does the model's call on each axis (problem / approach above or below the cohort median) match a reading of the
papers by a person who does not see the scores?

Twelve papers from 2020, all full-text controls of Mok 2020 in the 2020 papers test (`../papers_2020`), were each
labelled by one annotator (the first author) as novel or not novel on their problem and on their approach.

## What the annotator saw

- the paper's full text (PDF from PubMed Central; not included here, the PMCID is in each case's README, where
  "Paper: paper.pdf" refers to it);
- `cases/case_NN_<pmid>/README.md`: the paper's DeepSeek problem and approach sentences (from the full text) and those
  of its 10 nearest earlier papers by problem distance;
- `cases/case_NN_<pmid>/neighbours.csv`: all 20 nearest, with the same fields.

The annotator was told only that each axis had six novel and six not-novel papers, and saw no groups, distances or
percentiles. Groups were revealed after all 12 had been labelled.

## How the 12 were chosen

Mok's 100 full-text controls fall into four groups by whether their problem and approach percentiles are above or
below 50. From each group the three papers furthest into that corner were taken (largest
min(|p_P - 50|, |p_A - 50|)), and the 12 were shuffled with a fixed seed.

The selection and the case files were made with an earlier version of the scoring: the arithmetic mean of the 20
distances, and a candidate removed when a head author of the scored paper was any author of the candidate. With the
scoring in `../papers_2020` all 12 stay in their groups, and the neighbour lists are the same except for one paper in
cases 1 and 11 (among the 10 shown) and case 6 (among the 20, not the 10 shown). The current neighbours are in
`../papers_2020/out/neighbours.csv` (target `mok`, version `ft`, `pmid` = the case's PMID). The selection script is not
included.

## Files

    answers.csv    the annotator's answers as entered: Normal = not novel, Abnormal = novel
    cases/         what the annotator saw (without the PDFs)
    results.py     the annotator's labels next to the model's
    cholera_edit.py  case 5: the problem distance with and without "such as the cholera toxin B subunit" in the
                     problem sentence

## Run

    cd ../papers_2020 && python embed.py && python analyse.py   # out/scores.csv (see ../papers_2020/README.md)
    cd ../blind_test && python results.py                      # out/results.csv
    python cholera_edit.py                                     # prints the case 5 comparison

`results.csv` has one row per case: the problem and approach percentiles among Mok's full-text controls
(`problem_pct`, `approach_pct`), the model's label (novel when above the controls' median), the annotator's label,
and whether they agree. `results.py` also prints the number of agreements on each axis and on both.
