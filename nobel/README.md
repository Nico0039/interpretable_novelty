# Nobel test

Were papers by six Nobel laureates more often novel, when they were published, than other papers of the same year?

Laureate papers: 865 papers from 1970–1995 by Thomas Cech, Edwin Krebs, Eric Wieschaus, Stanley Prusiner, Günter
Blobel and Eric Kandel, found by PubMed author search (any author position; reviews, comments, editorials and letters
excluded). Unlike the HHMI test, which matched authors on surname and first initial, Cech, Krebs, Prusiner and Kandel
were searched with both initials ("Cech TR"); a check after the analysis found 12 of their papers listed
under the first initial only, which are not included (865 laureate papers instead of 877). Comparison: the 1970–1995 PubMed Central open-access corpus of the HHMI test, minus papers by the six
laureates.

Each paper's research problem and approach are written by DeepSeek from its title and abstract, and embedded with
tsAspire-biomed. Each paper is compared with its 20 nearest earlier papers by problem distance (for a laureate paper:
earlier corpus papers plus its own earlier references), after removing papers from the same lab head, using the
geometric mean of the distances. A paper is novel when these are high compared with corpus papers of the same year
(same rule as the HHMI test); laureate papers are compared with corpus papers by Fisher's exact test.

## Requirements

Python 3.11 and the packages in `../requirements.txt`. The embedding model,
`allenai/aspire-contextualsentence-singlem-biomed` (pinned to commit `4d35251`), is downloaded from Hugging Face on
first use.

## Data

Download from Zenodo ([10.5281/zenodo.24814132](https://doi.org/10.5281/zenodo.24814132)) and unzip in the folder that holds
this one, which places the files as follows:

    data/extractions.jsonl          DeepSeek problem / approach sentences: laureate papers, their references, corpus papers
    data/works.jsonl                laureate papers (laureate, PMID)
    data/refs.jsonl                 each laureate paper's OpenAlex references and which were kept
    data/records.jsonl              PubMed records of laureate papers and references (title, abstract, date, author keys)
    data/corpus_abstracts.jsonl.gz  corpus papers: PMID, title, abstract, PubMed date
    data/papers.jsonl.gz            corpus author keys and PMC dates (same file as in the HHMI test)
    data/vectors.npz                optional: precomputed vectors (otherwise made by embed.py)

## Run

    python embed.py     # data/vectors.npz (skip if downloaded)
    python analyse.py   # out/baseline.csv, out/laureate_works.csv, out/summary.csv

`summary.csv` has two settings: `main` (corpus papers + references as candidate neighbours) and `corpus_only`
(without the references), each at q = 50 (median) and q = 80 (top 20%).

## Files

    common.py    the six laureates, name and date helpers, sentence encoder
    embed.py     step 1: sentence vectors
    analyse.py   step 2: nearest earlier papers, novel labels, Fisher exact tests

## How the sentences were made

As in the HHMI test (DeepSeek V4.1 Flash, temperature 0, the same two prompts), but given each paper's title and
abstract instead of its full text. Corpus abstracts come from PubMed, or from the PMC XML when PubMed has none.
The sentences are provided because rerunning the model does not reproduce them exactly.
