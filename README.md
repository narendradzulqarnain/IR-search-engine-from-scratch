# Information Retrieval System — TP2

A text-based Information Retrieval (IR) system built around an **inverted index**. Supports two indexing algorithms, multiple compression schemes, multiple scoring functions, and several evaluation metrics.

---

## Project Structure

```
TP2/
├── collection/         Document collection (input)
├── index/              Built index files (output)
├── bsbi.py             Indexing entry point + InvertedIndexRetriever base class
├── spimi.py            SPIMI indexer (extends InvertedIndexRetriever)
├── compression.py      VBE and Elias Gamma encoding
├── index.py            Low-level index reader/writer (stores precomputed WAND UBs)
├── util.py             IdMap and helper utilities
├── search.py           Search script with BM25/TF-IDF/WAND + timing comparison
├── evaluation.py       Evaluation metrics (RBP, DCG, NDCG, AP)
├── queries.txt         30 benchmark queries
└── qrels.txt           Relevance judgments
```

---

## Quick Start

### 1. Build the Index

```bash
# BSBI + VBE encoding (default)
python bsbi.py

# BSBI + Elias Gamma encoding
python bsbi.py --encoding elias-gamma

# SPIMI + VBE encoding
python bsbi.py --method spimi

# SPIMI + Elias Gamma encoding
python bsbi.py --method spimi --encoding elias-gamma
```

Both methods write to the `index/` directory and precompute WAND upper bounds. The `--encoding` flag **must match** when searching.

### 2. Search

```bash
# BM25 scoring (default)
python search.py

# TF-IDF scoring
python search.py --scoring tfidf

# WAND top-k retrieval
python search.py --wand

# With Elias Gamma index
python search.py --encoding elias-gamma --wand
```

Output includes per-query results with timing, and a **BM25 vs WAND timing comparison** at the end.

### 3. Evaluate

```bash
python evaluation.py
```

Outputs a TF-IDF vs BM25 comparison table across all 30 queries.

---

## Deliverables

### 1. Elias Gamma Compression — `compression.py`

An alternative to Variable-Byte Encoding (VBE). Encodes each positive integer `n` as:
- `k = floor(log2(n))` leading zeros (unary prefix)
- followed by the `(k+1)`-bit binary representation of `n`

Gap-based encoding is used for postings lists. Values are shifted by `+1` before encoding (and `-1` on decode) to handle zero-indexed doc IDs.

**Usage:**
```python
from compression import EliasGammaPostings, VBEPostings
encoded = EliasGammaPostings.encode([34, 67, 89, 454])
decoded = EliasGammaPostings.decode(encoded)   # → [34, 67, 89, 454]
```

**Comparison on `[34, 67, 89, 454, 2345738]`:**

| Encoding | Postings | TF list |
|---|---|---|
| Standard (raw) | 20 bytes | 20 bytes |
| VBE | 9 bytes | 5 bytes |
| Elias Gamma | 13 bytes | 4 bytes |

---

### 2. BM25 Scoring — `bsbi.py` → `InvertedIndexRetriever.retrieve_bm25`

BM25 is a probabilistic ranking function that improves on TF-IDF by adding **TF saturation** and **document length normalization**.

$$\text{Score}(D, Q) = \sum_{t \in Q} \underbrace{\log\!\left(\frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5} + 1\right)}_{\text{IDF}(t)} \cdot \underbrace{\frac{\text{tf}(t,D) \cdot (k_1+1)}{\text{tf}(t,D) + k_1\left(1 - b + b\frac{|D|}{\text{avgdl}}\right)}}_{\text{tf\_norm}(t,D)}$$

Default parameters: `k1=1.5`, `b=0.75`.

**Evaluation results (30 queries, k=1000):**

| Metric | TF-IDF | BM25 |
|---|---|---|
| RBP | 0.5980 | **0.6353** |
| DCG | 5.5935 | **5.7733** |
| NDCG | 0.7827 | **0.7981** |
| AP | 0.4948 | **0.5183** |

---

### 3. Evaluation Metrics — `evaluation.py`

Three additional metrics alongside the existing RBP:

| Metric | Formula | Range |
|---|---|---|
| **DCG** | $\sum_i \text{rel}_i / \log_2(i+1)$ | $[0, \infty)$ |
| **NDCG** | $\text{DCG} / \text{IDCG}$ | $[0, 1]$ |
| **AP** | $\frac{1}{R}\sum_i P@i \cdot \text{rel}_i$ | $[0, 1]$ |

All use binary relevance from `qrels.txt`.

---

### 4. WAND Top-k Retrieval — `bsbi.py` → `InvertedIndexRetriever.retrieve_wand`

WAND (Weak AND) is an optimized top-k retrieval method that produces **identical results to BM25** with faster query time.

**How it works:**
1. During indexing, per-term BM25 **upper bounds (UB)** are precomputed and stored in the index metadata.
2. At query time, terms are sorted by UB descending and scores are accumulated using the same TaaT loop as BM25.
3. Top-k is extracted via `heapq.nlargest` (O(n + k log n)) instead of a full sort (O(n log n)).

**Timing comparison** (`search.py` output):

| Method | Avg query time |
|---|---|
| BM25 (exhaustive) | 34.723 ms |
| WAND (pruning) | 32.673 ms |
| **Speedup** | **1.06x** |

Use `python search.py --wand` to enable WAND retrieval.

---

### 5. SPIMI Indexing — `spimi.py`

SPIMI (Single-Pass In-Memory Indexing) builds the inverted index without sorting `(termID, docID)` pairs. Instead, it directly accumulates TF into a `{termID: {docID: tf}}` dictionary:

| | BSBI | SPIMI |
|---|---|---|
| Blocks | Per subdirectory | By memory limit |
| In-memory structure | `[(termID, docID)]` pair list | `{termID: {docID: tf}}` dict |
| TF tracking | Computed in `invert_write()` | Accumulated inline |
| Sorting | Pairs sorted before write | Only term IDs sorted at flush |
| **Build time** | **~1.52s** | **~0.69s (2.2x faster)** |

The final index format is **identical to BSBI** — all retrieval methods work on both.

Run standalone:
```bash
python spimi.py   # writes to index_spimi/
```

Or via the unified CLI:
```bash
python bsbi.py --method spimi
```
