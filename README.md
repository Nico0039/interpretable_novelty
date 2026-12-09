Provided here is a portion of the code for Interpretable & Fine-grained Novelty Detection via LLM Embedding ([arxiv](https://arxiv.org/abs/2611.37230)).

## Setup

1. **Python.** Create a conda environment with Python 3.11 and install the packages, from the repository's top folder:
   ```bash
   conda create -n novelty python=3.11
   conda activate novelty
   pip install -r requirements.txt
   ```
   A GPU is optional. It only speeds up computing the sentence vectors, which you can skip by using the precomputed ones in the data.

2. **Data.** Download `zenodo_data.zip` from Zenodo ([10.5281/zenodo.24814132](https://doi.org/10.5281/zenodo.24814132)) and unzip it in the repository's top folder:
   ```bash
   unzip zenodo_data.zip
   ```
   This puts each package's `data/` (and `hhmi/cache/`) folder in place. 

3. **Embedding model.** `allenai/aspire-contextualsentence-singlem-biomed` is downloaded from Hugging Face automatically the first time it's needed. This needs an internet connection once.

4. **Run.** Each folder's README has the details. In short:
   ```bash
   cd hhmi           && python knn_hhmi.py && python novel_share.py && python novel_share.py --q 80
   cd ../nobel       && python analyse.py
   cd ../papers_2020 && python analyse.py
   cd ../blind_test  && python results.py && python cholera_edit.py
   ```
   Results are written to each folder's `out/`. Run `papers_2020` before `blind_test`, which reads its results.

We do not provide the raw datasets that are obtained from external databases for this experiment. Nevertheless, we provide the cleaned and transformed dataset for the experiment. 
The code is structured as follows: 

```
├── requirements.txt
├── hhmi/                      HHMI test
│   ├── README.md
│   ├── common.py              loads the DeepSeek sentences, embeds them (cached in cache/)
│   ├── knn_hhmi.py            step 1: nearest earlier papers, mean distances
│   ├── novel_share.py         step 2: novel labels, shares by group, Fisher tests
│   └── prepare.py             reference only: how data/papers.jsonl.gz was built
├── nobel/                     Nobel test
│   ├── README.md
│   ├── common.py              laureates, name and date helpers, sentence encoder
│   ├── embed.py               step 1: sentence vectors
│   └── analyse.py             step 2: nearest earlier papers, novel labels, Fisher tests
├── papers_2020/               2020 papers test (Nakane, Specht, Mok)
│   ├── README.md
│   ├── common.py              date helper, sentence encoder
│   ├── embed.py               step 1: sentence vectors
│   ├── analyse.py             step 2: scores of targets and controls, neighbours
│   └── prepare.py             reference only: how data/ was built
└── blind_test/                blind test (12 controls of Mok 2020)
    ├── README.md
    ├── answers.csv            the annotator's answers
    ├── results.py             annotator vs model labels
    ├── cholera_edit.py        case 5 with an edited problem sentence
    └── cases/
        └── case_NN_<pmid>/    12 folders: what the annotator saw
            ├── README.md
            └── neighbours.csv
```


The Zenodo ZIP ([10.5281/zenodo.24814132](https://doi.org/10.5281/zenodo.24814132)) contains the following:
```
zenodo_data.zip
├── README.txt
├── hhmi/
│   ├── data/
│   │   ├── extract/
│   │   │   ├── problems_deepseek_1970_1989.jsonl
│   │   │   ├── approaches_deepseek_1970_1989.jsonl
│   │   │   ├── problems_deepseek.jsonl          1990-1995
│   │   │   └── approaches_deepseek.jsonl        1990-1995
│   │   ├── papers.jsonl.gz      dates, author keys, HHMI group
│   │   ├── hhmi_tags.tsv.gz     why each 1990-1995 paper was or was not labelled HHMI
│   │   └── investigators.csv    HHMI Investigators and tenure years
│   └── cache/                   optional: precomputed vectors
│       ├── problem.npz
│       └── approach.npz
├── nobel/
│   └── data/
│       ├── extractions.jsonl          DeepSeek sentences (title + abstract)
│       ├── works.jsonl                laureate papers
│       ├── refs.jsonl                 their references
│       ├── records.jsonl              PubMed records of laureate papers and references
│       ├── corpus_abstracts.jsonl.gz  corpus papers
│       ├── papers.jsonl.gz            corpus author keys and dates
│       └── vectors.npz                optional: precomputed vectors
└── papers_2020/
    └── data/
        ├── targets.json         the three target papers
        ├── peers.jsonl          MeSH peers and references per target
        ├── controls.jsonl       controls per target and their references
        ├── records.jsonl        PubMed records, with head authors
        ├── extractions.jsonl    DeepSeek sentences (abs: abstract, ft: full text)
        └── vectors.npz          optional: precomputed vectors
```
