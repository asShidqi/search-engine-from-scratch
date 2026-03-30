# Evaluation Notes

This file records evaluation settings and result summaries.

## Dataset
- Queries: `TP2/queries.txt`
- Relevance judgments: `TP2/qrels.txt`

## Metrics
- RBP
- DCG@10
- nDCG@10
- AP@1000

## Run Command
```bash
cd TP2
python evaluation.py
```

## Method Variants

From Python shell, you can evaluate different methods:

```python
from evaluation import load_qrels, eval

qrels = load_qrels()
eval(qrels, method="tfidf")
eval(qrels, method="bm25")
eval(qrels, method="wand_bm25")
eval(qrels, method="adaptive")
```

## Result Log Template
- Date:
- Retrieval method:
- Index compression:
- RBP:
- DCG@10:
- nDCG@10:
- AP@1000:
- Notes:
