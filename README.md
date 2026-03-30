# TBI Search Engine from Scratch

This project is a Python implementation of an Information Retrieval (IR) search engine for TP2. The system is built from scratch on top of the provided starter code and focuses on indexing, compression, ranking, and evaluation.

## Implemented Features

### 1. Bit-Level Compression Beyond VBE

The project adds Elias-Gamma compression as an additional bit-level postings codec.

- Idea: convert postings to gap-based values, then encode each positive integer with Elias-Gamma.
- Where implemented: `TP2/compression.py` (`EliasGammaPostings`).
- Also supports term-frequency encoding and decoding.

Elias-Gamma code for integer n (n >= 1):

```text
gamma(n) = 0^floor(log2(n)) + binary(n)
```

### 2. BM25 Scoring with Precomputed Document Statistics

The search engine supports BM25 ranking in addition to TF-IDF.

- Where implemented: `TP2/bsbi.py` (`retrieve_bm25`).
- Precomputed statistics: `doc_length` and `avg_doc_length` stored in index metadata.
- Metadata persistence: `TP2/index.py`.

BM25 formula:

```text
score(D, Q) = sum over t in Q of
idf(t) * ((tf(t,D) * (k1 + 1)) / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl)))

idf(t) = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
```

### 3. Additional Evaluation Metrics

In addition to RBP, the evaluator now reports DCG, nDCG, and AP.

- Where implemented: `TP2/evaluation.py`.
- Main methods: `dcg`, `ndcg`, `ap`, and `eval`.

Metric formulas:

```text
DCG@k   = sum_{i=1..k} rel_i / log2(i + 1)
nDCG@k  = DCG@k / IDCG@k
AP      = (1/R) * sum_{i=1..k} (P@i * rel_i)
```

### 4. WAND Top-K Retrieval for BM25

WAND is used to reduce full-document scoring by applying per-term upper bounds.

- Where implemented: `TP2/bsbi.py` (`retrieve_wand_bm25`).
- Extra metadata for upper bounds: `term_max_tf` in `TP2/index.py`.

High-level WAND flow:

1. Build per-term upper bound from index statistics.
2. Find a pivot document using accumulated upper bounds.
3. Score only pivot-matching candidates and skip blocks that cannot beat threshold.

## Bonus Features

### Bonus 1: SPIMI Indexing Mode

An additional indexing path is provided besides BSBI.

- Where implemented: `TP2/bsbi.py` (`spimi_invert_block`, `index_spimi`).

### Bonus 2: Adaptive Retrieval

A lightweight adaptive strategy is implemented using two-stage BM25 with pseudo relevance feedback.

- Where implemented: `TP2/bsbi.py` (`retrieve_adaptive`, `_extract_feedback_terms`).
- Stage 1: retrieve candidates with WAND BM25.
- Stage 2: expand query from top documents and retrieve again.
- Fusion:

```text
final_score(d) = alpha * initial_score(d) + (1 - alpha) * expanded_score(d)
```

## Implementation Map

- Indexing and retrieval pipeline: `TP2/bsbi.py`
- Compression algorithms: `TP2/compression.py`
- Inverted index storage and metadata: `TP2/index.py`
- Utilities and merging helpers: `TP2/util.py`
- Search demo runner: `TP2/search.py`
- Evaluation runner and metrics: `TP2/evaluation.py`

## Project Structure

- `TP2/collection/`: source document collection
- `TP2/index/`: generated merged index files
- `TP2/tmp/`: generated temporary intermediate indexes
- `TP2/queries.txt`: query set
- `TP2/qrels.txt`: relevance judgments

## How to Run

Run from repository root:

```bash
cd TP2
python bsbi.py
python search.py
python evaluation.py
```

Evaluate specific retrieval methods from Python shell:

```python
from evaluation import load_qrels, eval

qrels = load_qrels()
eval(qrels, method="tfidf")
eval(qrels, method="bm25")
eval(qrels, method="wand_bm25")
eval(qrels, method="adaptive")
```

## Documentation

- `docs/USAGE.md`
- `docs/FEATURES.md`
- `docs/EVALUATION.md`
