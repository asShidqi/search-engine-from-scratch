# Usage Guide

This guide explains how to run the search engine pipeline end-to-end.

## Prerequisites
- Python 3.10+ recommended.
- Run commands from the repository root.

## Run Indexing
The indexing step must run first.

```bash
cd TP2
python bsbi.py
```

Expected outcome:
- Inverted index files are generated in `TP2/index/`.

## Run Retrieval
Run sample queries with the adaptive retrieval demo.

```bash
cd TP2
python search.py
```

Expected outcome:
- Top ranked documents are printed for each query.

## Retrieval Methods

`BSBIIndex` currently provides:

- `retrieve_tfidf(query, k=10)`
- `retrieve_bm25(query, k=10, k1=1.2, b=0.75)`
- `retrieve_wand_bm25(query, k=10, k1=1.2, b=0.75)`
- `retrieve_adaptive(query, k=10, initial_k=100, expansion_terms=3, alpha=0.7)`

## Run Evaluation
Evaluate retrieval with query relevance judgments.

```bash
cd TP2
python evaluation.py
```

Expected outcome:
- Evaluation scores are printed in the terminal.

To evaluate a specific retrieval method:

```python
from evaluation import load_qrels, eval

qrels = load_qrels()
eval(qrels, method="tfidf")
eval(qrels, method="bm25")
eval(qrels, method="wand_bm25")
eval(qrels, method="adaptive")
```

## Notes
- Always run indexing before retrieval and evaluation.
- Collection files can be replaced with your own data, but keep directory structure consistent.
