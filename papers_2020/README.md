# 2020 papers test

Are three papers published after the embedding model's training data (S2ORC, 2019) novel compared with papers from
the same year on the same topics?

    nakane   Nakane et al. 2020, Nature (PMID 33087931)
    specht   Specht et al. 2021, Genome Biology (PMID 33504367)
    mok      Mok et al. 2020, Nature (PMID 32641830)

Each target is compared with 100 control papers from its publication year that share a MeSH major topic with it,
scored the same way. Each paper's research problem and approach are written by DeepSeek, once from the title and
abstract (version `abs`) and once from the full text (version `ft`), and embedded with tsAspire-biomed. Each scored
paper is compared with its 20 nearest strictly earlier papers in the target's pool by problem distance, after removing
papers sharing a head author with it (last author; in `ft` also the corresponding authors), using the geometric mean of
the distances (N_P, N_A). Percentiles and thresholds are taken over the target's controls; a paper is novel when
N_P > T_P, or N_P < T_P and N_A > T_A (same rule as the HHMI test), at q = 50 (median) and q = 80.

## Requirements

Python 3.11 and the packages in `../requirements.txt`. The embedding model,
`allenai/aspire-contextualsentence-singlem-biomed` (pinned to commit `4d35251`), is downloaded from Hugging Face on
first use.

## Data

Download from Zenodo ([10.5281/zenodo.24814132](https://doi.org/10.5281/zenodo.24814132)) and unzip in the folder that holds
this one, which places the files as follows:

    data/targets.json        the three targets' PubMed records
    data/peers.jsonl         per target: MeSH peers 2018-2019 and kept references
    data/controls.jsonl      per target: the drawn controls (abs_control / ft_control flags) and their kept references
    data/records.jsonl       PubMed records of all these papers (title, abstract, date, author keys) and head_keys_ft
    data/extractions.jsonl   DeepSeek problem / approach sentences (ids abs:<pmid>, ft:<pmid>)
    data/vectors.npz         optional: precomputed vectors (otherwise made by embed.py)

## Run

    python embed.py     # data/vectors.npz (skip if downloaded)
    python analyse.py   # out/scores.csv, out/neighbours.csv

`scores.csv` has one row per scored paper (`role` = target or control) and text version: pool size, number of
controls, N_P, N_A, their percentiles among the controls (p_P, p_A), the thresholds and labels at q = 50 and 80.
`neighbours.csv` lists each scored paper's 20 nearest neighbours with their problem and approach distances.
The blind test (`../blind_test`) reads its 12 papers' scores from `scores.csv`.

## Files

    common.py    date helper, sentence encoder
    embed.py     step 1: sentence vectors
    analyse.py   step 2: nearest earlier papers, percentiles, novel labels
    prepare.py   reference only: how data/ was built from the original project files (its inputs are not included)

## How the data were collected

- Pool of each target: PubMed papers from 2018-2019 sharing any of the target's MeSH major topics (journal articles
  with an abstract; no reviews, comments, editorials or letters), plus the target's OpenAlex references that have a
  PMID and a PubMed abstract, are strictly earlier than the target and are not reviews, comments, editorials or letters.
- Controls: PubMed papers from the target's publication year with the same MeSH filter, other targets left out,
  shuffled with a fixed seed. The abstract controls are the first 100; the full-text controls are the first 100 with a
  PMC full text (research article or brief report, at least 2,000 characters). Their references, kept by the same rule
  as the target's, are added to the pool. The draw came from a live PubMed search, so `controls.jsonl` records it.
- Full texts: PubMed Central (the `pmc-oa-opendata` bucket); a paper has an `ft` version only when its full text is a
  research article or brief report of at least 2,000 characters.
- Sentences: DeepSeek V4.1 Flash, temperature 0, with the prompts of the HHMI test, given the title and abstract
  (`abs`) or the full text (`ft`). The sentences are provided because rerunning the model does not reproduce them
  exactly.
