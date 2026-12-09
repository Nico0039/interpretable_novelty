# HHMI test

Are papers from HHMI Investigators' labs (1990–1995) more often novel than other papers of the same year?

Each paper is described by two sentences written by DeepSeek from its full text: its research problem and its
research approach. The sentences are embedded with tsAspire-biomed. For every 1990–1995 paper, `knn_hhmi.py` finds
its 20 nearest earlier papers by problem distance, after removing papers from the same lab head, and takes the
geometric mean of its problem and approach distances to them. `novel_share.py` labels a paper novel when these are
high compared with other papers of the same year, and compares the share of novel papers between groups.

## Requirements

Python 3.11 and the packages in `../requirements.txt` (`pip install -r ../requirements.txt`). The embedding model,
`allenai/aspire-contextualsentence-singlem-biomed` (pinned to commit `4d35251`), is downloaded from Hugging Face on
first use.

## Data

Download from Zenodo ([10.5281/zenodo.24814132](https://doi.org/10.5281/zenodo.24814132)) and unzip in the folder that holds
this one, which places the files as follows:

    data/extract/problems_deepseek_1970_1989.jsonl     DeepSeek problem sentences, 1970–1989 papers
    data/extract/approaches_deepseek_1970_1989.jsonl   DeepSeek approach sentences, 1970–1989 papers
    data/extract/problems_deepseek.jsonl               DeepSeek problem sentences, 1990–1995 papers
    data/extract/approaches_deepseek.jsonl             DeepSeek approach sentences, 1990–1995 papers
    data/papers.jsonl.gz       per paper: publication date, author keys, HHMI group (built by prepare.py)
    data/hhmi_tags.tsv.gz      per 1990–1995 paper: why it was or was not labelled HHMI
    data/investigators.csv     HHMI Investigators and their tenure years (from archived hhmi.org pages)
    cache/problem.npz, cache/approach.npz    optional: precomputed sentence vectors

Without `cache/`, the vectors are computed on the first run, which is slow on a CPU.

## Run

    python knn_hhmi.py             # out/knn_hhmi.csv, out/summary.csv
    python novel_share.py          # median rule:  out/novel_share.csv, out/novel_labels.csv
    python novel_share.py --q 80   # top-20% rule: out/novel_share_q80.csv, out/novel_labels_q80.csv

## Files

    common.py        loads the DeepSeek sentences and embeds them (cached in cache/)
    knn_hhmi.py      step 1: nearest earlier papers and mean distances for each 1990–1995 paper
    novel_share.py   step 2: novel labels, share of novel papers by group, Fisher exact tests
    prepare.py       reference only: how data/papers.jsonl.gz was built (its inputs are not included)

## How the sentences were made

DeepSeek V4.1 Flash, temperature 0, given each paper's full PMC text (title, abstract, body, figure captions), one
call per sentence:

    Problem:  Read the paper in detail. Write out the research problem being addressed in one sentence. Ensure it is
              comprehensive yet concise and that how the problem is being addressed is not included.
    Approach: Read the paper in detail. Write out the approach in one sentence. It should be written in a
              comprehensive yet concise manner. The sentence should solely describe the research approach.

The sentences are provided because rerunning the model does not reproduce them exactly.
