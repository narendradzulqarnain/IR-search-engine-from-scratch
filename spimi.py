import os
import pickle
import contextlib
import heapq

from index import InvertedIndexReader, InvertedIndexWriter
from util import IdMap, sorted_merge_posts_and_tfs
from compression import VBEPostings
from bsbi import InvertedIndexRetriever
from tqdm import tqdm


class SPIMIIndex(InvertedIndexRetriever):
    """
    SPIMI (Single-Pass In-Memory Indexing) indexer.

    Inherits all retrieval methods from InvertedIndexRetriever.

    Unlike BSBI, which sorts (termID, docID) pairs per block, SPIMI
    builds a {termID: {docID: tf}} dictionary directly in memory and
    flushes it to disk when the number of accumulated tokens reaches
    memory_limit. Blocks are defined by memory, not by directory.

    The output index format is identical to BSBI, so any retrieval
    method from InvertedIndexRetriever works on both.

    Attributes
    ----------
    _intermediate : List[str]
        Names of intermediate index files flushed to disk.
    """

    def __init__(self, data_dir, output_dir, postings_encoding,
                 index_name='main_index'):
        super().__init__(data_dir, output_dir, postings_encoding, index_name)
        self._intermediate = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _flush(self, token_dict, flush_id):
        """
        Write a token_dict to a sorted intermediate index file.

        token_dict format: {termID: {docID: tf}}
        Term IDs are sorted before writing so the file is ready for
        heap-based merging.

        Parameters
        ----------
        token_dict : dict {int: dict {int: int}}
        flush_id : int
            Unique suffix used to name this intermediate file.
        """
        index_id = f'spimi_intermediate_{flush_id}'
        self._intermediate.append(index_id)

        with InvertedIndexWriter(index_id, self.postings_encoding,
                                 directory=self.output_dir) as index:
            for term_id in sorted(token_dict.keys()):
                df_dict = token_dict[term_id]
                doc_ids = sorted(df_dict.keys())
                tf_list = [df_dict[d] for d in doc_ids]
                index.append(term_id, doc_ids, tf_list)

    def _merge(self, indices, merged_index):
        """
        External Merge Sort: merge all intermediate indices into one.
        Identical logic to BSBIIndex.merge().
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

    # ------------------------------------------------------------------
    # Main indexing
    # ------------------------------------------------------------------

    def index(self, memory_limit=1_000_000):
        """
        Run SPIMI indexing: single pass over all documents in data_dir.

        Tokens are added directly to an in-memory dictionary with TF
        counts accumulated inline — no sorting of (termID, docID) pairs.
        When token_count reaches memory_limit, the dictionary is flushed
        to a sorted intermediate index file and cleared.

        After all documents are processed, all intermediate files are
        merged into the final main index.

        Parameters
        ----------
        memory_limit : int
            Max number of tokens to hold in memory before flushing to disk.
            Default: 1_000_000.
        """
        os.makedirs(self.output_dir, exist_ok=True)

        token_dict  = {}   # {termID: {docID: tf}}
        token_count = 0
        flush_id    = 0

        block_dirs = sorted(next(os.walk(self.data_dir))[1])

        for block_dir in tqdm(block_dirs, desc='SPIMI Indexing'):
            dir_path = os.path.join('.', self.data_dir, block_dir)
            for filename in next(os.walk(dir_path))[2]:
                docname = os.path.join(dir_path, filename).replace('\\', '/')
                doc_id  = self.doc_id_map[docname]

                with open(docname, 'r', encoding='utf8',
                          errors='surrogateescape') as f:
                    for token in f.read().split():
                        term_id = self.term_id_map[token]

                        # Accumulate TF directly — no pair sorting needed
                        if term_id not in token_dict:
                            token_dict[term_id] = {}
                        token_dict[term_id][doc_id] = \
                            token_dict[term_id].get(doc_id, 0) + 1
                        token_count += 1

                        if token_count >= memory_limit:
                            self._flush(token_dict, flush_id)
                            flush_id   += 1
                            token_dict  = {}
                            token_count = 0

        # Flush any remaining tokens
        if token_dict:
            self._flush(token_dict, flush_id)

        self.save()

        with InvertedIndexWriter(self.index_name, self.postings_encoding,
                                 directory=self.output_dir) as merged_index:
            with contextlib.ExitStack() as stack:
                indices = [
                    stack.enter_context(
                        InvertedIndexReader(idx_id, self.postings_encoding,
                                            directory=self.output_dir)
                    )
                    for idx_id in self._intermediate
                ]
                self._merge(indices, merged_index)
                
        self.precompute_wand_ub()

        print(f'SPIMI indexing complete: '
              f'{len(self._intermediate)} intermediate flush(es), '
              f'{len(self.doc_id_map)} documents, '
              f'{len(self.term_id_map)} unique terms.')


if __name__ == '__main__':

    spimi = SPIMIIndex(
        data_dir='collection',
        postings_encoding=VBEPostings,
        output_dir='index_spimi',
    )
    spimi.index(memory_limit=1_000_000)

    print('\nSample BM25 search (SPIMI index):')
    queries = [
        'lipid metabolism in toxemia',
        'alkylated with radioactive iodoacetate',
    ]
    for q in queries:
        print(f'\nQuery: {q}')
        for score, doc in spimi.retrieve_bm25(q, k=5):
            print(f'  {doc:40s}  {score:.4f}')
