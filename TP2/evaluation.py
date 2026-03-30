import re
import math
from bsbi import BSBIIndex
from compression import VBEPostings

######## >>>>> sebuah IR metric: RBP p = 0.8

def rbp(ranking, p = 0.8):
  """ menghitung search effectiveness metric score dengan 
      Rank Biased Precision (RBP)

      Parameters
      ----------
      ranking: List[int]
         vektor biner seperti [1, 0, 1, 1, 1, 0]
         gold standard relevansi dari dokumen di rank 1, 2, 3, dst.
         Contoh: [1, 0, 1, 1, 1, 0] berarti dokumen di rank-1 relevan,
                 di rank-2 tidak relevan, di rank-3,4,5 relevan, dan
                 di rank-6 tidak relevan
        
      Returns
      -------
      Float
        score RBP
  """
  score = 0.
  for i in range(1, len(ranking)):
    pos = i - 1
    score += ranking[pos] * (p ** (i - 1))
  return (1 - p) * score

def dcg(ranking, k = None):
  """Menghitung Discounted Cumulative Gain (DCG)."""
  if k is None:
    k = len(ranking)

  score = 0.
  limit = min(k, len(ranking))
  for i in range(limit):
    rel = ranking[i]
    if rel > 0:
      score += rel / math.log2(i + 2)
  return score

def ndcg(ranking, num_relevant, k = None):
  """Menghitung normalized DCG (nDCG)."""
  if k is None:
    k = len(ranking)

  ideal_ranking = [1] * min(num_relevant, k)
  ideal_score = dcg(ideal_ranking, k = k)
  if ideal_score == 0:
    return 0.
  return dcg(ranking, k = k) / ideal_score

def ap(ranking, k = None):
  """Menghitung Average Precision (AP)."""
  if k is None:
    k = len(ranking)

  limit = min(k, len(ranking))
  rel_count = 0
  precision_sum = 0.
  for i in range(limit):
    if ranking[i] == 1:
      rel_count += 1
      precision_sum += rel_count / (i + 1)

  if rel_count == 0:
    return 0.
  return precision_sum / rel_count


######## >>>>> memuat qrels

def load_qrels(qrel_file = "qrels.txt", max_q_id = 30, max_doc_id = 1033):
  """ memuat query relevance judgment (qrels) 
      dalam format dictionary of dictionary
      qrels[query id][document id]

      dimana, misal, qrels["Q3"][12] = 1 artinya Doc 12
      relevan dengan Q3; dan qrels["Q3"][10] = 0 artinya
      Doc 10 tidak relevan dengan Q3.

  """
  qrels = {"Q" + str(i) : {i:0 for i in range(1, max_doc_id + 1)} \
                 for i in range(1, max_q_id + 1)}
  with open(qrel_file) as file:
    for line in file:
      parts = line.strip().split()
      qid = parts[0]
      did = int(parts[1])
      qrels[qid][did] = 1
  return qrels

######## >>>>> EVALUASI !

def eval(qrels, query_file = "queries.txt", k = 1000, method = "tfidf"):
  """ 
    loop ke semua 30 query, hitung score di setiap query,
    lalu hitung MEAN SCORE over those 30 queries.
    untuk setiap query, kembalikan top-1000 documents
  """
  BSBI_instance = BSBIIndex(data_dir = 'collection', \
                          postings_encoding = VBEPostings, \
                          output_dir = 'index')

  with open(query_file) as file:
    rbp_scores = []
    dcg_scores = []
    ndcg_scores = []
    ap_scores = []
    for qline in file:
      parts = qline.strip().split()
      qid = parts[0]
      query = " ".join(parts[1:])

      # HATI-HATI, doc id saat indexing bisa jadi berbeda dengan doc id
      # yang tertera di qrels
      ranking = []
      if method == "bm25":
        results = BSBI_instance.retrieve_bm25(query, k = k)
      elif method == "wand_bm25":
        results = BSBI_instance.retrieve_wand_bm25(query, k = k)
      elif method == "adaptive":
        _, results = BSBI_instance.retrieve_adaptive(query, k = k)
      else:
        results = BSBI_instance.retrieve_tfidf(query, k = k)

      for (score, doc) in results:
          did = int(re.search(r'\/.*\/.*\/(.*)\.txt', doc).group(1))
          ranking.append(qrels[qid][did])

      num_relevant = sum(qrels[qid].values())
      rbp_scores.append(rbp(ranking))
      dcg_scores.append(dcg(ranking, k = 10))
      ndcg_scores.append(ndcg(ranking, num_relevant, k = 10))
      ap_scores.append(ap(ranking, k = 1000))

  print(f"Hasil evaluasi {method.upper()} terhadap 30 queries")
  print("RBP score    =", sum(rbp_scores) / len(rbp_scores))
  print("DCG@10       =", sum(dcg_scores) / len(dcg_scores))
  print("nDCG@10      =", sum(ndcg_scores) / len(ndcg_scores))
  print("AP@1000      =", sum(ap_scores) / len(ap_scores))

if __name__ == '__main__':
  qrels = load_qrels()

  assert qrels["Q1"][166] == 1, "qrels salah"
  assert qrels["Q1"][300] == 0, "qrels salah"

  eval(qrels)