# Usage Guide

This guide explains how to run the search engine pipeline end-to-end.

## Prerequisites
- Python 3.10+ recommended.
- Run commands from the project root.

## Run Indexing
The indexing step must run first.

```bash
cd TP2
python bsbi.py
```

Expected outcome:
- Inverted index files are generated in `TP2/index/`.

## Run Retrieval
Run sample queries with the current retrieval method.

```bash
cd TP2
python search.py
```

Expected outcome:
- Top ranked documents are printed for each query.

## Run Evaluation
Evaluate retrieval with query relevance judgments.

```bash
cd TP2
python evaluation.py
```

Expected outcome:
- Evaluation scores are printed in the terminal.

## Notes
- Always run indexing before retrieval and evaluation.
- Collection files can be replaced with your own data, but keep directory structure consistent.
