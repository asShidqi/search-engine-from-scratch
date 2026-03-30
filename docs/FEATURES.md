# Feature Overview

This document maps implementation output to assignment requirements.

## Core Requirements

1. Additional bit-level compression besides VBE
Implemented with Elias-Gamma in `compression.py` through `EliasGammaPostings`.

2. BM25 scoring with document statistics
Implemented in `bsbi.py` using persistent `doc_length` and `avg_doc_length` metadata in `index.py`.

3. Additional evaluation metrics (DCG, nDCG, AP)
Implemented in `evaluation.py` and reported together with RBP.

4. WAND top-k retrieval for BM25
Implemented in `bsbi.py` with index metadata support (`term_max_tf`) for term upper bounds.

## Bonus Features

1. SPIMI indexing mode
Implemented as `index_spimi()` in `bsbi.py`.

2. Adaptive retrieval
Implemented as a two-stage BM25 strategy with pseudo relevance feedback in `bsbi.py`.
