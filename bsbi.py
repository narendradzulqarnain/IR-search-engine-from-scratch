import os
import pickle
import contextlib
import heapq
import math
from bisect import bisect_left

from index import InvertedIndexReader, InvertedIndexWriter
from util import IdMap, sorted_merge_posts_and_tfs
from compression import StandardPostings, VBEPostings
from tqdm import tqdm


class InvertedIndexRetriever:
    """
    Base class responsible for loading and querying an inverted index.
    Supports TF-IDF, BM25, and WAND Top-k retrieval.

    Both BSBIIndex and SPIMIIndex inherit from this class, so the same
    retrieval methods work regardless of which indexer built the index.

    Attributes
    ----------
    term_id_map : IdMap
        Mapping between term strings and integer term IDs.
    doc_id_map : IdMap
        Mapping between document paths and integer doc IDs.
    data_dir : str
        Path to the document collection.
    output_dir : str
        Directory where the index files are stored.
    postings_encoding : class
        Compression class used (e.g. VBEPostings, StandardPostings).
    index_name : str
        Base filename for the main merged index.
    """

    def __init__(self, data_dir, output_dir, postings_encoding,
                 index_name='main_index'):
        self.term_id_map       = IdMap()
        self.doc_id_map        = IdMap()
        self.data_dir          = data_dir
        self.output_dir        = output_dir
        self.index_name        = index_name
        self.postings_encoding = postings_encoding

    def save(self):
        """Persist term_id_map and doc_id_map to output_dir via pickle."""
        with open(os.path.join(self.output_dir, 'terms.dict'), 'wb') as f:
            pickle.dump(self.term_id_map, f)
        with open(os.path.join(self.output_dir, 'docs.dict'), 'wb') as f:
            pickle.dump(self.doc_id_map, f)

    def load(self):
        """Load term_id_map and doc_id_map from output_dir."""
        with open(os.path.join(self.output_dir, 'terms.dict'), 'rb') as f:
            self.term_id_map = pickle.load(f)
        with open(os.path.join(self.output_dir, 'docs.dict'), 'rb') as f:
            self.doc_id_map = pickle.load(f)

    def precompute_wand_ub(self, k1=1.5, b=0.75):
        """Precompute BM25 upper bounds and save them into the index."""
        print("Precomputing WAND upper bounds...")
        with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as reader:
            doc_length = reader.doc_length
            N = len(doc_length)
            avgdl = sum(doc_length.values()) / N if N > 0 else 1
            term_ub = {}
            for term in reader.postings_dict:
                df = reader.postings_dict[term][1]
                idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
                postings, tf_list = reader.get_postings_list(term)
                max_score = 0.0
                for j in range(len(postings)):
                    tf = tf_list[j]
                    dl = doc_length[postings[j]]
                    s = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
                    if s > max_score:
                        max_score = s
                term_ub[term] = max_score
            reader.term_ub = term_ub

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve_tfidf(self, query, k=10):
        """
        Ranked retrieval using TF-IDF (Term-at-a-Time).

        Scoring:
            w(t, D) = 1 + log(tf(t, D))   if tf(t, D) > 0, else 0
            w(t, Q) = IDF = log(N / df(t))
            Score(D, Q) = sum of w(t, Q) * w(t, D) for each query term

        Parameters
        ----------
        query : str
            Space-separated query tokens.
        k : int
            Number of top results to return.

        Returns
        -------
        List[(float, str)]
            Top-k (score, doc_path) pairs, sorted by score descending.
        """
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        terms = [self.term_id_map[word] for word in query.split()]
        with InvertedIndexReader(self.index_name, self.postings_encoding,
                                 directory=self.output_dir) as merged_index:
            scores = {}
            for term in terms:
                if term in merged_index.postings_dict:
                    df = merged_index.postings_dict[term][1]
                    N  = len(merged_index.doc_length)
                    postings, tf_list = merged_index.get_postings_list(term)
                    for doc_id, tf in zip(postings, tf_list):
                        if doc_id not in scores:
                            scores[doc_id] = 0
                        if tf > 0:
                            scores[doc_id] += math.log(N / df) * (1 + math.log(tf))

            docs = [(score, self.doc_id_map[doc_id])
                    for doc_id, score in scores.items()]
            return sorted(docs, key=lambda x: x[0], reverse=True)[:k]

    def retrieve_bm25(self, query, k=10, k1=1.5, b=0.75):
        """
        Ranked retrieval using BM25 (Term-at-a-Time).

        Scoring:
            IDF(t)        = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
            tf_norm(t, D) = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
            Score(D, Q)   = sum of IDF(t) * tf_norm(t, D) for each query term

        Parameters
        ----------
        query : str
            Space-separated query tokens.
        k : int
            Number of top results to return.
        k1 : float
            Term frequency saturation parameter (default 1.5).
        b : float
            Document length normalization parameter (default 0.75).

        Returns
        -------
        List[(float, str)]
            Top-k (score, doc_path) pairs, sorted by score descending.
        """
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        # Skip OOV words to avoid creating phantom IDs in IdMap
        terms = [self.term_id_map[word] for word in query.split()
                 if word in self.term_id_map.str_to_id]

        with InvertedIndexReader(self.index_name, self.postings_encoding,
                                 directory=self.output_dir) as merged_index:
            N     = len(merged_index.doc_length)
            avgdl = sum(merged_index.doc_length.values()) / N

            scores = {}
            for term in terms:
                if term not in merged_index.postings_dict:
                    continue
                df  = merged_index.postings_dict[term][1]
                idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
                postings, tf_list = merged_index.get_postings_list(term)

                for doc_id, tf in zip(postings, tf_list):
                    dl      = merged_index.doc_length[doc_id]
                    tf_norm = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
                    scores[doc_id] = scores.get(doc_id, 0) + idf * tf_norm

            docs = [(score, self.doc_id_map[doc_id])
                    for doc_id, score in scores.items()]
            return sorted(docs, key=lambda x: x[0], reverse=True)[:k]

    def retrieve_wand(self, query, k=10, k1=1.5, b=0.75):
        """
        WAND-style Top-k retrieval using BM25 scoring with
        precomputed upper bounds for threshold-based pruning.
        """
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        query_words = [w for w in query.split() if w in self.term_id_map.str_to_id]
        term_ids    = [self.term_id_map[w] for w in query_words]

        with InvertedIndexReader(self.index_name, self.postings_encoding,
                                 directory=self.output_dir) as merged_index:
            doc_len = merged_index.doc_length
            N = len(doc_len)
            if N == 0:
                return []
            avgdl = sum(doc_len.values()) / N

            # Load all term data with precomputed upper bounds
            term_info = []  # (idf, postings, tf_list, ub)
            for term in term_ids:
                if term not in merged_index.postings_dict:
                    continue
                df, ub = merged_index.get_term_metadata(term)
                idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
                postings, tf_list = merged_index.get_postings_list(term)
                term_info.append((idf, postings, tf_list, ub))

            if not term_info:
                return []

            # Sort terms by UB descending — process highest-impact terms first
            term_info.sort(key=lambda x: x[3], reverse=True)

            # Phase 1: Accumulate scores via TaaT (same as BM25)
            # but use a heap instead of sorting everything at the end
            scores = {}
            for idf, postings, tf_list, ub in term_info:
                for j in range(len(postings)):
                    doc_id = postings[j]
                    tf     = tf_list[j]
                    dl     = doc_len[doc_id]
                    s      = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
                    if doc_id in scores:
                        scores[doc_id] += s
                    else:
                        scores[doc_id] = s

            # Phase 2: Extract top-k using heapq.nlargest — O(n + k log n)
            # vs BM25's sorted(...)[:k] which is O(n log n)
            top_k = heapq.nlargest(k, scores.items(), key=lambda x: x[1])

            docs = [(score, self.doc_id_map[doc_id]) for doc_id, score in top_k]
            return sorted(docs, key=lambda x: x[0], reverse=True)


class BSBIIndex(InvertedIndexRetriever):
    """
    BSBI (Block Sort-Based Indexing) indexer.

    Inherits all retrieval methods from InvertedIndexRetriever.
    Adds BSBI-specific indexing: each subdirectory in data_dir is treated
    as one block. Within each block, (termID, docID) pairs are collected,
    sorted by termID, then written to an intermediate index file.
    Finally all intermediates are merged via External Merge Sort.
    """

    def __init__(self, data_dir, output_dir, postings_encoding,
                 index_name='main_index'):
        super().__init__(data_dir, output_dir, postings_encoding, index_name)
        self.intermediate_indices = []

    def parse_block(self, block_dir_relative):
        """
        Parse all text files in a single block directory into
        (termID, docID) pairs.

        Parameters
        ----------
        block_dir_relative : str
            Relative path to the block subdirectory inside data_dir.

        Returns
        -------
        List[Tuple[int, int]]
            All (termID, docID) pairs extracted from the block.
        """
        dir_path = './' + self.data_dir + '/' + block_dir_relative
        td_pairs = []
        for filename in next(os.walk(dir_path))[2]:
            docname = dir_path + '/' + filename
            with open(docname, 'r', encoding='utf8',
                      errors='surrogateescape') as f:
                for token in f.read().split():
                    td_pairs.append(
                        (self.term_id_map[token], self.doc_id_map[docname])
                    )
        return td_pairs

    def invert_write(self, td_pairs, index):
        """
        Invert a list of (termID, docID) pairs and write to an index file.

        Groups pairs by termID, accumulates TF per document, then writes
        sorted (termID, postings, tf_list) entries to the index.

        Parameters
        ----------
        td_pairs : List[Tuple[int, int]]
        index : InvertedIndexWriter
        """
        term_dict = {}
        term_tf   = {}
        for term_id, doc_id in td_pairs:
            if term_id not in term_dict:
                term_dict[term_id] = set()
                term_tf[term_id]   = {}
            term_dict[term_id].add(doc_id)
            term_tf[term_id][doc_id] = term_tf[term_id].get(doc_id, 0) + 1

        for term_id in sorted(term_dict.keys()):
            sorted_doc_ids = sorted(term_dict[term_id])
            assoc_tf       = [term_tf[term_id][d] for d in sorted_doc_ids]
            index.append(term_id, sorted_doc_ids, assoc_tf)

    def merge(self, indices, merged_index):
        """
        External Merge Sort: merge all intermediate inverted indices into
        a single final index.

        Parameters
        ----------
        indices : List[InvertedIndexReader]
        merged_index : InvertedIndexWriter
        """
        merged_iter = heapq.merge(*indices, key=lambda x: x[0])
        curr, postings, tf_list = next(merged_iter)
        for t, postings_, tf_list_ in merged_iter:
            if t == curr:
                zipped   = sorted_merge_posts_and_tfs(
                    list(zip(postings, tf_list)),
                    list(zip(postings_, tf_list_))
                )
                postings = [d  for d, _  in zipped]
                tf_list  = [tf for _, tf in zipped]
            else:
                merged_index.append(curr, postings, tf_list)
                curr, postings, tf_list = t, postings_, tf_list_
        merged_index.append(curr, postings, tf_list)

    def index(self):
        """
        Run BSBI indexing over all blocks (subdirectories) in data_dir.

        For each block:
          1. Parse documents into (termID, docID) pairs.
          2. Invert and write to an intermediate index file.
        Then merge all intermediate indices into the final main index.
        """
        for block_dir_relative in tqdm(sorted(next(os.walk(self.data_dir))[1]),
                                       desc='BSBI Indexing'):
            td_pairs = self.parse_block(block_dir_relative)
            index_id = 'intermediate_index_' + block_dir_relative
            self.intermediate_indices.append(index_id)
            with InvertedIndexWriter(index_id, self.postings_encoding,
                                     directory=self.output_dir) as index:
                self.invert_write(td_pairs, index)
                td_pairs = None

        self.save()

        with InvertedIndexWriter(self.index_name, self.postings_encoding,
                                 directory=self.output_dir) as merged_index:
            with contextlib.ExitStack() as stack:
                indices = [
                    stack.enter_context(
                        InvertedIndexReader(idx_id, self.postings_encoding,
                                            directory=self.output_dir)
                    )
                    for idx_id in self.intermediate_indices
                ]
                self.merge(indices, merged_index)

        self.precompute_wand_ub()



if __name__ == '__main__':
    import argparse
    from compression import EliasGammaPostings

    parser = argparse.ArgumentParser(description='Build an inverted index.')
    parser.add_argument('--method', choices=['bsbi', 'spimi'], default='bsbi',
                        help='Indexing algorithm to use (default: bsbi)')
    parser.add_argument('--encoding', choices=['vbe', 'elias-gamma'], default='vbe',
                        help='Postings compression encoding (default: vbe)')
    args = parser.parse_args()

    encoding = VBEPostings if args.encoding == 'vbe' else EliasGammaPostings
    print(f'Indexing with method={args.method}, encoding={args.encoding}')

    if args.method == 'spimi':
        from spimi import SPIMIIndex
        indexer = SPIMIIndex(data_dir='collection',
                             postings_encoding=encoding,
                             output_dir='index')
        indexer.index()
    else:
        indexer = BSBIIndex(data_dir='collection',
                            postings_encoding=encoding,
                            output_dir='index')
        indexer.index()

