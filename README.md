# TBI Search Engine from Scratch

This repository contains Programming Assignment 2 for the Information Retrieval course (TBI): building a search engine from scratch in Python.

## Recommended Repository Name
Use a descriptive GitHub repository name instead of `TP2`, for example:
- `tbi-search-engine-from-scratch` (recommended)
- `ui-tbi-ir-search-engine`
- `bsbi-bm25-wand-search-engine`

## Assignment Deliverables
- Source code must be stored on your GitHub repository.
- Documentation must be written in English.
- Documentation must highlight important features and explain usage.
- Submission is done by emailing the GitHub link to the lecturer.

## Repository Layout
- `TP2/collection/`: document collection used for indexing.
- `TP2/index/`: final merged inverted index (generated).
- `TP2/tmp/`: temporary intermediate indexes (generated).
- `TP2/bsbi.py`: indexing pipeline and retrieval methods.
- `TP2/compression.py`: postings compression algorithms.
- `TP2/index.py`: inverted index reader/writer and metadata.
- `TP2/util.py`: utility classes and helper functions.
- `TP2/search.py`: retrieval example script.
- `TP2/evaluation.py`: retrieval effectiveness evaluation.
- `TP2/queries.txt`: evaluation query set.
- `TP2/qrels.txt`: relevance judgments.

## Quick Start
1. Build the index first.
2. Run retrieval examples.
3. Run evaluation metrics.

```bash
cd TP2
python bsbi.py
python search.py
python evaluation.py
```

## Documentation
Detailed usage and feature notes are available in:
- `docs/USAGE.md`
- `docs/FEATURES.md`
- `docs/EVALUATION.md`
- `docs/SUBMISSION.md`
