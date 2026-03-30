import argparse
import time
from bsbi import InvertedIndexRetriever
from compression import VBEPostings, EliasGammaPostings

parser = argparse.ArgumentParser(description='Search the inverted index.')
parser.add_argument('--scoring', choices=['tfidf', 'bm25'], default='bm25',
                    help='Scoring function to use (default: bm25)')
parser.add_argument('--encoding', choices=['vbe', 'elias-gamma'], default='vbe',
                    help='Postings encoding used when the index was built (default: vbe)')
parser.add_argument('--wand', action='store_true',
                    help='Use WAND top-k retrieval instead of exhaustive scoring')
args = parser.parse_args()

encoding = VBEPostings if args.encoding == 'vbe' else EliasGammaPostings

retriever = InvertedIndexRetriever(data_dir='collection',
                                   postings_encoding=encoding,
                                   output_dir='index')

if args.wand:
    retrieve_fn = retriever.retrieve_wand
    method_name = 'WAND'
elif args.scoring == 'bm25':
    retrieve_fn = retriever.retrieve_bm25
    method_name = 'BM25'
else:
    retrieve_fn = retriever.retrieve_tfidf
    method_name = 'TF-IDF'

queries = ["alkylated with radioactive iodoacetate",
           "psychodrama for disturbed children",
           "lipid metabolism in toxemia and normal pregnancy"]

print(f"Scoring: {method_name}  |  Encoding: {args.encoding}\n")

times = []
for query in queries:
    print("Query  : ", query)
    print("Results:")
    t0 = time.perf_counter()
    results = retrieve_fn(query, k=10)
    elapsed = time.perf_counter() - t0
    times.append(elapsed)
    for score, doc in results:
        print(f"  {doc:40s}  {score:>.3f}")
    print(f"  (query time: {elapsed*1000:.3f} ms)\n")

# --- Timing summary: BM25 vs WAND ---
print("=" * 50)
print("Timing comparison (BM25 vs WAND):")
times_bm25 = []
times_wand = []
for query in queries:
    t0 = time.perf_counter()
    retriever.retrieve_bm25(query, k=10)
    times_bm25.append(time.perf_counter() - t0)

    t0 = time.perf_counter()
    retriever.retrieve_wand(query, k=10)
    times_wand.append(time.perf_counter() - t0)

avg_bm25_ms = sum(times_bm25) / len(times_bm25) * 1000
avg_wand_ms = sum(times_wand) / len(times_wand) * 1000
speedup     = avg_bm25_ms / avg_wand_ms if avg_wand_ms > 0 else float('inf')
print(f"  BM25 : {avg_bm25_ms:>8.3f} ms (avg)")
print(f"  WAND : {avg_wand_ms:>8.3f} ms (avg)")
print(f"  WAND speedup: {speedup:.2f}x")