import os
import pickle
import contextlib
import heapq
import time
import math
from collections import Counter

from index import InvertedIndexReader, InvertedIndexWriter
from util import IdMap, sorted_merge_posts_and_tfs
from compression import StandardPostings, VBEPostings
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable):
        return iterable

class BSBIIndex:
    """
    Attributes
    ----------
    term_id_map(IdMap): Untuk mapping terms ke termIDs
    doc_id_map(IdMap): Untuk mapping relative paths dari dokumen (misal,
                    /collection/0/gamma.txt) to docIDs
    data_dir(str): Path ke data
    output_dir(str): Path ke output index files
    postings_encoding: Lihat di compression.py, kandidatnya adalah StandardPostings,
                    VBEPostings, dsb.
    index_name(str): Nama dari file yang berisi inverted index
    """
    def __init__(self, data_dir, output_dir, postings_encoding, index_name = "main_index"):
        self.term_id_map = IdMap()
        self.doc_id_map = IdMap()
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.index_name = index_name
        self.postings_encoding = postings_encoding

        # Untuk menyimpan nama-nama file dari semua intermediate inverted index
        self.intermediate_indices = []

    def save(self):
        """Menyimpan doc_id_map and term_id_map ke output directory via pickle"""

        with open(os.path.join(self.output_dir, 'terms.dict'), 'wb') as f:
            pickle.dump(self.term_id_map, f)
        with open(os.path.join(self.output_dir, 'docs.dict'), 'wb') as f:
            pickle.dump(self.doc_id_map, f)

    def load(self):
        """Memuat doc_id_map and term_id_map dari output directory"""

        with open(os.path.join(self.output_dir, 'terms.dict'), 'rb') as f:
            self.term_id_map = pickle.load(f)
        with open(os.path.join(self.output_dir, 'docs.dict'), 'rb') as f:
            self.doc_id_map = pickle.load(f)

    def parse_block(self, block_dir_relative):
        """
        Lakukan parsing terhadap text file sehingga menjadi sequence of
        <termID, docID> pairs.

        Gunakan tools available untuk Stemming Bahasa Inggris

        JANGAN LUPA BUANG STOPWORDS!

        Untuk "sentence segmentation" dan "tokenization", bisa menggunakan
        regex atau boleh juga menggunakan tools lain yang berbasis machine
        learning.

        Parameters
        ----------
        block_dir_relative : str
            Relative Path ke directory yang mengandung text files untuk sebuah block.

            CATAT bahwa satu folder di collection dianggap merepresentasikan satu block.
            Konsep block di soal tugas ini berbeda dengan konsep block yang terkait
            dengan operating systems.

        Returns
        -------
        List[Tuple[Int, Int]]
            Returns all the td_pairs extracted from the block
            Mengembalikan semua pasangan <termID, docID> dari sebuah block (dalam hal
            ini sebuah sub-direktori di dalam folder collection)

        Harus menggunakan self.term_id_map dan self.doc_id_map untuk mendapatkan
        termIDs dan docIDs. Dua variable ini harus 'persist' untuk semua pemanggilan
        parse_block(...).
        """
        dir = "./" + self.data_dir + "/" + block_dir_relative
        td_pairs = []
        for filename in next(os.walk(dir))[2]:
            docname = dir + "/" + filename
            with open(docname, "r", encoding = "utf8", errors = "surrogateescape") as f:
                for token in f.read().split():
                    td_pairs.append((self.term_id_map[token], self.doc_id_map[docname]))

        return td_pairs

    def invert_write(self, td_pairs, index):
        """
        Melakukan inversion td_pairs (list of <termID, docID> pairs) dan
        menyimpan mereka ke index. Disini diterapkan konsep BSBI dimana 
        hanya di-mantain satu dictionary besar untuk keseluruhan block.
        Namun dalam teknik penyimpanannya digunakan srategi dari SPIMI
        yaitu penggunaan struktur data hashtable (dalam Python bisa
        berupa Dictionary)

        ASUMSI: td_pairs CUKUP di memori

        Di Tugas Pemrograman 1, kita hanya menambahkan term dan
        juga list of sorted Doc IDs. Sekarang di Tugas Pemrograman 2,
        kita juga perlu tambahkan list of TF.

        Parameters
        ----------
        td_pairs: List[Tuple[Int, Int]]
            List of termID-docID pairs
        index: InvertedIndexWriter
            Inverted index pada disk (file) yang terkait dengan suatu "block"
        """
        term_dict = {}
        term_tf = {}
        for term_id, doc_id in td_pairs:
            if term_id not in term_dict:
                term_dict[term_id] = set()
                term_tf[term_id] = {}
            term_dict[term_id].add(doc_id)
            if doc_id not in term_tf[term_id]:
                term_tf[term_id][doc_id] = 0
            term_tf[term_id][doc_id] += 1
        for term_id in sorted(term_dict.keys()):
            sorted_doc_id = sorted(list(term_dict[term_id]))
            assoc_tf = [term_tf[term_id][doc_id] for doc_id in sorted_doc_id]
            index.append(term_id, sorted_doc_id, assoc_tf)

    def spimi_invert_block(self, block_dir_relative, index):
        """
        Melakukan inversion langsung per-block dengan gaya SPIMI.

        Berbeda dengan parse_block() + invert_write(), metode ini tidak
        membuat list td_pairs global, melainkan langsung mengupdate dictionary
        term->(doc->tf) ketika membaca token dokumen.
        """
        dir = "./" + self.data_dir + "/" + block_dir_relative
        term_tf = {}

        for filename in next(os.walk(dir))[2]:
            docname = dir + "/" + filename
            doc_id = self.doc_id_map[docname]

            with open(docname, "r", encoding = "utf8", errors = "surrogateescape") as f:
                for token in f.read().split():
                    term_id = self.term_id_map[token]
                    if term_id not in term_tf:
                        term_tf[term_id] = {}
                    if doc_id not in term_tf[term_id]:
                        term_tf[term_id][doc_id] = 0
                    term_tf[term_id][doc_id] += 1

        for term_id in sorted(term_tf.keys()):
            postings = sorted(term_tf[term_id].keys())
            tf_list = [term_tf[term_id][doc_id] for doc_id in postings]
            index.append(term_id, postings, tf_list)

    def merge(self, indices, merged_index):
        """
        Lakukan merging ke semua intermediate inverted indices menjadi
        sebuah single index.

        Ini adalah bagian yang melakukan EXTERNAL MERGE SORT

        Gunakan fungsi orted_merge_posts_and_tfs(..) di modul util

        Parameters
        ----------
        indices: List[InvertedIndexReader]
            A list of intermediate InvertedIndexReader objects, masing-masing
            merepresentasikan sebuah intermediate inveted index yang iterable
            di sebuah block.

        merged_index: InvertedIndexWriter
            Instance InvertedIndexWriter object yang merupakan hasil merging dari
            semua intermediate InvertedIndexWriter objects.
        """
        # kode berikut mengasumsikan minimal ada 1 term
        merged_iter = heapq.merge(*indices, key = lambda x: x[0])
        curr, postings, tf_list = next(merged_iter) # first item
        for t, postings_, tf_list_ in merged_iter: # from the second item
            if t == curr:
                zip_p_tf = sorted_merge_posts_and_tfs(list(zip(postings, tf_list)), \
                                                      list(zip(postings_, tf_list_)))
                postings = [doc_id for (doc_id, _) in zip_p_tf]
                tf_list = [tf for (_, tf) in zip_p_tf]
            else:
                merged_index.append(curr, postings, tf_list)
                curr, postings, tf_list = t, postings_, tf_list_
        merged_index.append(curr, postings, tf_list)

    def _query_to_known_term_ids(self, query):
        """
        Convert query string to existing term IDs only.

        Using IdMap[...] with string keys can create new term IDs; retrieval
        should ignore unknown terms instead.
        """
        terms = []
        for word in query.split():
            term_id = self.term_id_map.str_to_id.get(word)
            if term_id is not None:
                terms.append(term_id)
        return terms

    def retrieve_tfidf(self, query, k = 10):
        """
        Melakukan Ranked Retrieval dengan skema TaaT (Term-at-a-Time).
        Method akan mengembalikan top-K retrieval results.

        w(t, D) = (1 + log tf(t, D))       jika tf(t, D) > 0
                = 0                        jika sebaliknya

        w(t, Q) = IDF = log (N / df(t))

        Score = untuk setiap term di query, akumulasikan w(t, Q) * w(t, D).
                (tidak perlu dinormalisasi dengan panjang dokumen)

        catatan: 
            1. informasi DF(t) ada di dictionary postings_dict pada merged index
            2. informasi TF(t, D) ada di tf_li
            3. informasi N bisa didapat dari doc_length pada merged index, len(doc_length)

        Parameters
        ----------
        query: str
            Query tokens yang dipisahkan oleh spasi

            contoh: Query "universitas indonesia depok" artinya ada
            tiga terms: universitas, indonesia, dan depok

        Result
        ------
        List[(int, str)]
            List of tuple: elemen pertama adalah score similarity, dan yang
            kedua adalah nama dokumen.
            Daftar Top-K dokumen terurut mengecil BERDASARKAN SKOR.

        JANGAN LEMPAR ERROR/EXCEPTION untuk terms yang TIDAK ADA di collection.

        """
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        terms = self._query_to_known_term_ids(query)
        if len(terms) == 0:
            return []

        with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:

            scores = {}
            for term in terms:
                if term in merged_index.postings_dict:
                    df = merged_index.postings_dict[term][1]
                    N = len(merged_index.doc_length)
                    postings, tf_list = merged_index.get_postings_list(term)
                    for i in range(len(postings)):
                        doc_id, tf = postings[i], tf_list[i]
                        if doc_id not in scores:
                            scores[doc_id] = 0
                        if tf > 0:
                            scores[doc_id] += math.log(N / df) * (1 + math.log(tf))

            # Top-K
            docs = [(score, self.doc_id_map[doc_id]) for (doc_id, score) in scores.items()]
            return sorted(docs, key = lambda x: x[0], reverse = True)[:k]

    def retrieve_bm25(self, query, k = 10, k1 = 1.2, b = 0.75):
        """
        Melakukan Ranked Retrieval dengan skema BM25.

        score(D, Q) = sum_{t in Q} idf(t) *
            ((tf(t,D) * (k1 + 1)) / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl)))

        Unknown terms pada query akan diabaikan.
        """
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        terms = self._query_to_known_term_ids(query)
        if len(terms) == 0:
            return []

        with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:
            N = len(merged_index.doc_length)
            if N == 0:
                return []

            avgdl = merged_index.avg_doc_length
            if avgdl == 0:
                avgdl = sum(merged_index.doc_length.values()) / N
            if avgdl == 0:
                return []

            scores = {}
            for term in terms:
                if term not in merged_index.postings_dict:
                    continue

                df = merged_index.postings_dict[term][1]
                idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
                postings, tf_list = merged_index.get_postings_list(term)

                for i in range(len(postings)):
                    doc_id, tf = postings[i], tf_list[i]
                    dl = merged_index.doc_length.get(doc_id, 0)
                    denom = tf + k1 * (1 - b + b * (dl / avgdl))
                    if denom == 0:
                        continue

                    score = idf * ((tf * (k1 + 1)) / denom)
                    if doc_id not in scores:
                        scores[doc_id] = 0
                    scores[doc_id] += score

            docs = [(score, self.doc_id_map[doc_id]) for (doc_id, score) in scores.items()]
            return sorted(docs, key = lambda x: x[0], reverse = True)[:k]

    def retrieve_wand_bm25(self, query, k = 10, k1 = 1.2, b = 0.75):
        """
        Melakukan Top-K BM25 retrieval dengan skema WAND.

        WAND menggunakan upper bound per-term untuk melakukan pruning
        candidate dokumen, sehingga tidak semua dokumen harus diskor penuh.
        """
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        terms = self._query_to_known_term_ids(query)
        if len(terms) == 0:
            return []

        with InvertedIndexReader(self.index_name, self.postings_encoding, directory = self.output_dir) as merged_index:
            N = len(merged_index.doc_length)
            if N == 0:
                return []

            avgdl = merged_index.avg_doc_length
            if avgdl == 0:
                avgdl = sum(merged_index.doc_length.values()) / N
            if avgdl == 0:
                return []

            postings_data = []
            for term in terms:
                if term not in merged_index.postings_dict:
                    continue

                df = merged_index.postings_dict[term][1]
                idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
                postings, tf_list = merged_index.get_postings_list(term)
                if len(postings) == 0:
                    continue

                max_tf = merged_index.term_max_tf.get(term, max(tf_list))
                ub_denom = max_tf + k1 * (1 - b + b * (1 / avgdl))
                upper_bound = 0
                if ub_denom > 0:
                    upper_bound = idf * ((max_tf * (k1 + 1)) / ub_denom)

                postings_data.append({
                    "term": term,
                    "idf": idf,
                    "upper_bound": upper_bound,
                    "postings": postings,
                    "tf_list": tf_list,
                    "cursor": 0,
                })

            if len(postings_data) == 0:
                return []

            topk = []
            threshold = 0.0

            while True:
                active = [entry for entry in postings_data if entry["cursor"] < len(entry["postings"])]
                if len(active) == 0:
                    break

                active.sort(key = lambda e: e["postings"][e["cursor"]])

                ub_sum = 0.0
                pivot_pos = -1
                pivot_doc = None
                for i, entry in enumerate(active):
                    ub_sum += entry["upper_bound"]
                    pivot_doc = entry["postings"][entry["cursor"]]
                    if ub_sum > threshold:
                        pivot_pos = i
                        break

                if pivot_pos == -1:
                    break

                min_doc = active[0]["postings"][active[0]["cursor"]]

                if min_doc == pivot_doc:
                    score = 0.0
                    for entry in active:
                        cur = entry["cursor"]
                        if entry["postings"][cur] == min_doc:
                            tf = entry["tf_list"][cur]
                            dl = merged_index.doc_length.get(min_doc, 0)
                            denom = tf + k1 * (1 - b + b * (dl / avgdl))
                            if denom > 0:
                                score += entry["idf"] * ((tf * (k1 + 1)) / denom)
                            entry["cursor"] += 1

                    if score > 0:
                        if len(topk) < k:
                            heapq.heappush(topk, (score, min_doc))
                            if len(topk) == k:
                                threshold = topk[0][0]
                        elif score > topk[0][0]:
                            heapq.heapreplace(topk, (score, min_doc))
                            threshold = topk[0][0]
                else:
                    target = pivot_doc
                    for entry in active[:pivot_pos + 1]:
                        cur = entry["cursor"]
                        postings = entry["postings"]
                        while cur < len(postings) and postings[cur] < target:
                            cur += 1
                        entry["cursor"] = cur

            docs = [(score, self.doc_id_map[doc_id]) for (score, doc_id) in topk]
            return sorted(docs, key = lambda x: x[0], reverse = True)

    def _extract_feedback_terms(self, docs, query, top_docs = 5, expansion_terms = 3):
        """Extract expansion terms from top retrieved documents."""
        query_terms = set(query.split())
        term_counter = Counter()

        for _, doc_path in docs[:top_docs]:
            try:
                with open(doc_path, "r", encoding = "utf8", errors = "surrogateescape") as f:
                    tokens = f.read().split()
                for token in tokens:
                    if token not in query_terms:
                        term_counter[token] += 1
            except OSError:
                continue

        return [term for term, _ in term_counter.most_common(expansion_terms)]

    def retrieve_adaptive(self, query, k = 10, initial_k = 100, expansion_terms = 3, alpha = 0.7):
        """
        Lightweight adaptive retrieval with two-stage BM25.

        Stage 1:
            Retrieve initial candidates using WAND BM25.
        Stage 2:
            Expand query from top documents (pseudo relevance feedback),
            retrieve again, then fuse scores.

        Returns
        -------
        Tuple[str, List[(float, str)]]
            Selected method tag and final ranked documents.
        """
        budget = max(k, initial_k)
        initial_results = self.retrieve_wand_bm25(query, k = budget)
        if len(initial_results) == 0:
            return ("adaptive_bm25_prf", [])

        feedback_terms = self._extract_feedback_terms(initial_results, query, expansion_terms = expansion_terms)
        if len(feedback_terms) == 0:
            return ("adaptive_bm25_prf", initial_results[:k])

        expanded_query = query + " " + " ".join(feedback_terms)
        expanded_results = self.retrieve_wand_bm25(expanded_query, k = budget)

        fused_scores = {}
        for score, doc_path in initial_results:
            fused_scores[doc_path] = fused_scores.get(doc_path, 0.0) + alpha * score

        for score, doc_path in expanded_results:
            fused_scores[doc_path] = fused_scores.get(doc_path, 0.0) + (1 - alpha) * score

        fused_ranked = [(score, doc_path) for doc_path, score in fused_scores.items()]
        fused_ranked.sort(key = lambda x: x[0], reverse = True)
        return ("adaptive_bm25_prf", fused_ranked[:k])

    def index(self):
        """
        Base indexing code
        BAGIAN UTAMA untuk melakukan Indexing dengan skema BSBI (blocked-sort
        based indexing)

        Method ini scan terhadap semua data di collection, memanggil parse_block
        untuk parsing dokumen dan memanggil invert_write yang melakukan inversion
        di setiap block dan menyimpannya ke index yang baru.
        """
        # loop untuk setiap sub-directory di dalam folder collection (setiap block)
        for block_dir_relative in tqdm(sorted(next(os.walk(self.data_dir))[1])):
            td_pairs = self.parse_block(block_dir_relative)
            index_id = 'intermediate_index_'+block_dir_relative
            self.intermediate_indices.append(index_id)
            with InvertedIndexWriter(index_id, self.postings_encoding, directory = self.output_dir) as index:
                self.invert_write(td_pairs, index)
                td_pairs = None
    
        self.save()

        with InvertedIndexWriter(self.index_name, self.postings_encoding, directory = self.output_dir) as merged_index:
            with contextlib.ExitStack() as stack:
                indices = [stack.enter_context(InvertedIndexReader(index_id, self.postings_encoding, directory=self.output_dir))
                               for index_id in self.intermediate_indices]
                self.merge(indices, merged_index)

    def index_spimi(self):
        """
        Alternative indexing mode: SPIMI-style direct block inversion.

        Metode ini tetap menggunakan blok koleksi yang sama, namun setiap
        block diproses dengan dictionary in-memory secara langsung tanpa td_pairs.
        """
        for block_dir_relative in tqdm(sorted(next(os.walk(self.data_dir))[1])):
            index_id = 'spimi_intermediate_index_' + block_dir_relative
            self.intermediate_indices.append(index_id)
            with InvertedIndexWriter(index_id, self.postings_encoding, directory = self.output_dir) as index:
                self.spimi_invert_block(block_dir_relative, index)

        self.save()

        with InvertedIndexWriter(self.index_name, self.postings_encoding, directory = self.output_dir) as merged_index:
            with contextlib.ExitStack() as stack:
                indices = [stack.enter_context(InvertedIndexReader(index_id, self.postings_encoding, directory=self.output_dir))
                           for index_id in self.intermediate_indices]
                self.merge(indices, merged_index)


if __name__ == "__main__":

    BSBI_instance = BSBIIndex(data_dir = 'collection', \
                              postings_encoding = VBEPostings, \
                              output_dir = 'index')
    BSBI_instance.index() # memulai indexing!
