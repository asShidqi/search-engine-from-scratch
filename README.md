# TBI Search Engine

Python-based search engine project for Information Retrieval coursework.

## Recommended Repository Name

Use a descriptive repository name instead of a generic label:

- `tbi-search-engine-from-scratch` (recommended)
- `ui-tbi-ir-search-engine`
- `bsbi-bm25-wand-search-engine`

## Implemented Highlights

- BSBI indexing pipeline.
- Elias-Gamma bit-level compression in addition to VBE.
- TF-IDF, BM25, and WAND BM25 retrieval.
- Adaptive retrieval (two-stage BM25 with pseudo relevance feedback).
- Evaluation metrics: RBP, DCG, nDCG, AP.
- Bonus indexing mode: SPIMI.

## Project Structure

- `TP2/collection/`: source document collection.
- `TP2/index/`: generated merged index files.
- `TP2/tmp/`: generated temporary intermediate indexes.
- `TP2/bsbi.py`: indexing and retrieval logic.
- `TP2/compression.py`: postings compression implementations.
- `TP2/index.py`: inverted index reader/writer and metadata.
- `TP2/util.py`: utility classes and helper functions.
- `TP2/search.py`: retrieval demo script.
- `TP2/evaluation.py`: evaluation pipeline.
- `TP2/queries.txt`: query set.
- `TP2/qrels.txt`: relevance judgments.

## Quick Start

Run from repository root:

```bash
cd TP2
python bsbi.py
python search.py
python evaluation.py
```

## Documentation

- `docs/USAGE.md`
- `docs/FEATURES.md`
- `docs/EVALUATION.md`
