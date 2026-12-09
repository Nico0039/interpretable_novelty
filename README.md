Provided here is a portion of the code for Interpretable & Fine-grained Novelty Detection via LLM Embedding ([arxiv](https://arxiv.org/abs/2611.37230)).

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
