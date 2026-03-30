# Feature Overview

This document maps implementation output to assignment requirements.

## Core Requirements

1. Additional bit-level compression besides VBE
Status: Implemented with Elias-Gamma in `compression.py`.

2. BM25 scoring with document statistics
Status: Implemented in `bsbi.py` with persistent `doc_length` and `avg_doc_length` metadata in `index.py`.

3. Additional evaluation metrics (DCG, nDCG, AP)
Status: Implemented in `evaluation.py` and reported together with RBP.

4. WAND top-k retrieval for BM25
Status: Implemented in `bsbi.py` with index metadata support for term upper bounds.

## Bonus Features

1. SPIMI indexing mode
Status: Implemented as `index_spimi()` in `bsbi.py`.

2. Adaptive retrieval
Status: Implemented as a two-stage BM25 strategy with pseudo relevance feedback in `bsbi.py`.
