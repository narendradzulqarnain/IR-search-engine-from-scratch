import re
import math
import time
from bsbi import InvertedIndexRetriever
from compression import VBEPostings

######## >>>>> Metric: Rank Biased Precision (RBP, p = 0.8)

def rbp(ranking, p=0.8):
    """
    Compute Rank Biased Precision (RBP).

    Parameters
    ----------
    ranking : List[int]
        Binary relevance vector, e.g. [1, 0, 1, 1] where 1 = relevant.

    Returns
    -------
    float
        RBP score.
    """
    score = 0.
    for i in range(1, len(ranking)):
        score += ranking[i - 1] * (p ** (i - 1))
    return (1 - p) * score


######## >>>>> Metric: Discounted Cumulative Gain (DCG)

def dcg(ranking):
    """
    Compute Discounted Cumulative Gain.

    DCG = sum_i  rel_i / log2(i + 1)   (1-indexed ranks)

    Parameters
    ----------
    ranking : List[int]
        Binary relevance vector.

    Returns
    -------
    float
        DCG score.
    """
    return sum(rel / math.log2(i + 2)
               for i, rel in enumerate(ranking)
               if rel > 0)


######## >>>>> Metric: Normalized DCG (NDCG)

def ndcg(ranking):
    """
    Compute Normalized Discounted Cumulative Gain.

    NDCG = DCG / IDCG  where IDCG is the DCG of the ideal ranking.

    Parameters
    ----------
    ranking : List[int]
        Binary relevance vector.

    Returns
    -------
    float
        NDCG score in [0, 1].
    """
    ideal = sorted(ranking, reverse=True)
    idcg  = dcg(ideal)
    return dcg(ranking) / idcg if idcg > 0 else 0.0


######## >>>>> Metric: Average Precision (AP)

def ap(ranking):
    """
    Compute Average Precision.

    AP = (1 / R) * sum_i  P@i * rel_i,
    where R = total number of relevant documents, P@i = precision at rank i.

    Parameters
    ----------
    ranking : List[int]
        Binary relevance vector.

    Returns
    -------
    float
        AP score in [0, 1].
    """
    R = sum(ranking)
    if R == 0:
        return 0.0
    hits, score = 0, 0.0
    for i, rel in enumerate(ranking):
        if rel == 1:
            hits  += 1
            score += hits / (i + 1)
    return score / R


######## >>>>> Load relevance judgments (qrels)

def load_qrels(qrel_file='qrels.txt', max_q_id=30, max_doc_id=1033):
    """
    Load query relevance judgments into a nested dictionary.

    qrels[query_id][doc_id] = 1 if relevant, 0 otherwise.

    Parameters
    ----------
    qrel_file : str
    max_q_id : int
    max_doc_id : int

    Returns
    -------
    dict {str: dict {int: int}}
    """
    qrels = {'Q' + str(i): {j: 0 for j in range(1, max_doc_id + 1)}
             for i in range(1, max_q_id + 1)}
    with open(qrel_file) as f:
        for line in f:
            parts = line.strip().split()
            qrels[parts[0]][int(parts[1])] = 1
    return qrels


######## >>>>> Helper: build binary relevance vector from result list

def build_ranking(results, qrels, qid):
    """
    Convert a list of (score, doc_path) pairs into a binary relevance vector
    by looking up each document's ID in qrels.
    """
    ranking = []
    for _, doc in results:
        did = int(re.search(r'(\d+)\.txt$', doc).group(1))
        ranking.append(qrels[qid][did])
    return ranking


######## >>>>> Evaluation loop

def eval(qrels, query_file='queries.txt', k=1000):
    """
    Evaluate TF-IDF and BM25 over all queries in query_file.
    Computes mean RBP, DCG, NDCG, and AP across all queries and
    prints a side-by-side comparison table.
    Also benchmarks average query time for BM25 vs WAND.

    Parameters
    ----------
    qrels : dict
    query_file : str
    k : int
        Number of results per query to retrieve and evaluate.
    """
    retriever = InvertedIndexRetriever(data_dir='collection',
                                       postings_encoding=VBEPostings,
                                       output_dir='index')

    metrics = ['rbp', 'dcg', 'ndcg', 'ap']
    fns     = {'rbp': rbp, 'dcg': dcg, 'ndcg': ndcg, 'ap': ap}
    scores  = {
        'tfidf': {m: [] for m in metrics},
        'bm25':  {m: [] for m in metrics},
    }

    with open(query_file) as file:
        for qline in file:
            parts = qline.strip().split()
            qid   = parts[0]
            query = ' '.join(parts[1:])

            # Note: doc IDs assigned during indexing may differ from qrels doc IDs
            ranking_tfidf = build_ranking(retriever.retrieve_tfidf(query, k=k), qrels, qid)
            ranking_bm25  = build_ranking(retriever.retrieve_bm25(query, k=k), qrels, qid)

            for m in metrics:
                scores['tfidf'][m].append(fns[m](ranking_tfidf))
                scores['bm25'][m].append(fns[m](ranking_bm25))

    # --- Metrics table (TF-IDF vs BM25) ---
    print(f"{'Metric':<8}  {'TF-IDF':>10}  {'BM25':>10}")
    print(f"{'-------':<8}  {'--------':>10}  {'--------':>10}")
    for m in metrics:
        avg_tfidf = sum(scores['tfidf'][m]) / len(scores['tfidf'][m])
        avg_bm25  = sum(scores['bm25'][m])  / len(scores['bm25'][m])
        print(f"{m.upper():<8}  {avg_tfidf:>10.4f}  {avg_bm25:>10.4f}")


if __name__ == '__main__':
    qrels = load_qrels()

    assert qrels['Q1'][166] == 1, 'qrels load error'
    assert qrels['Q1'][300] == 0, 'qrels load error'

    eval(qrels)