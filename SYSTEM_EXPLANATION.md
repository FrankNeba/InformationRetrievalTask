# UBaSearch — Complete System Architecture & Technical Guide

This document explains the entire **UBaSearch** Information Retrieval (IR) system, how each module works, the design decisions made for the Cranfield 1400 collection, and the measured experimental results.

---

## 1. System Architecture

UBaSearch is divided into an **offline indexing pipeline** and an **online query & evaluation pipeline**:

```mermaid
flowchart LR
    D["Cranfield Data<br/>(cran.all.1400, cran.qry, cranqrel)"] --> C["cranfield.py<br/>(Parser)"]
    C --> T["textproc.py<br/>(Tokenise, Stop Words, Porter Stem)"]
    T --> I["index.py<br/>(Positional Inverted Index + Norms)"]
    I -->|Save / Load| S[("results/<br/>index_stem.pkl / .json")]
    S --> B["boolean.py<br/>(AND, OR, NOT, Phrases)"]
    S --> R["ranking.py<br/>(TF-IDF Cosine, BM25)"]
    R --> M6["improve.py<br/>(Rocchio PRF)"]
    B --> UI["app.py<br/>(CLI & Web UI)"]
    M6 --> UI
    R --> E["metrics.py + run_experiments.py<br/>(P@10, MAP, nDCG@10)"]
    M6 --> E
```

---

## 2. Module-by-Module Explanation

### 2.1 Data Ingestion (`cranfield.py`)
Reads the three Cranfield files:
- **`cran.all.1400` (1,400 records):** Each document starts with `.I <id>` and contains `.T` (title), `.A` (authors), `.B` (bibliographic source), and `.W` (abstract). `doc_text(doc)` concatenates `.T` and `.W` safely using `.get()`.
- **`cran.qry` (225 queries):** Query `.I` IDs in `cran.qry` are non-consecutive (`001, 002, 004, ..., 365`), whereas `cranqrel` numbers queries sequentially `1..225` in file order. `load_queries()` preserves the original `.I` as `"id"` and assigns sequential `"qid"` (`1..225`) so evaluation joins on the right query.
- **`cranqrel` (1,837 judgments):** Stores `{qid: {doc_id: code}}` without discarding grades. On Cleverdon's scale, `1` is a complete answer, `2` highly relevant, `3` useful, `4` minimum interest, and `-1` (225 lines, one per query) is unannotated/excluded.
- **Empty documents 471 and 995:** Both records have empty `.T` and `.W` fields. They are kept in the index with `doc_length = 0` so document IDs `1..1400` remain aligned with `cranqrel`.

### 2.2 Text Processing (`textproc.py` — Milestone M1)
Provides a single shared pipeline `process(text, stop=True, stem=True)` used identically for both documents and queries:
1. **Tokenisation:** Lower-cases text and extracts alphanumeric tokens with `re.findall(r"[a-z0-9]+", text.lower())`.
2. **Stop-word removal:** Drops the 198 English stop words from `data/english_stopwords.txt` when `stop=True`.
3. **Porter stemming:** Applies Porter's stemming algorithm when `stem=True` (the built-in pure-Python Porter 1980 stemmer, so results match on every machine) with a memoised `_STEM_CACHE` dictionary for speed.

### 2.3 Positional Inverted Index (`index.py` — Milestone M2)
`InvertedIndex` builds and stores:
- **`postings`:** `dict[str, dict[int, list[int]]]` mapping `term -> {doc_id: [positions]}`. Term positions are numbered *after* stop-word removal.
- **`doc_lengths`:** `dict[int, int]` storing the processed token count $L_d$ of each document, plus `N = 1400` and `avg_dl`.
- **`tfidf_norms`:** Precomputed L2 vector length $\|d\|_2$ for each document so TF-IDF cosine ranking does not recompute document norms at query time.
- **Persistence:** `save()` and `load()` support both binary `pickle` (`.pkl`, `0.86 MB`) and `JSON` (`.json`, `1.44 MB`, converting JSON string keys back to `int` on reload).

**Measured Index Statistics:**

| Configuration | Vocabulary | Postings | Tokens | Avg Length | Highest `df` |
| :--- | ---: | ---: | ---: | ---: | :--- |
| No stop-word removal, no stemming | 7,467 | 122,680 | 242,776 | 173.4 | `of` (1,394) |
| Stop words removed, no stemming | 7,348 | 92,608 | 143,833 | 102.7 | `flow` (702) |
| Stop words removed, Porter stemming | 4,715 | 86,564 | 143,833 | 102.7 | `flow` (730) |

### 2.4 Boolean & Phrase Queries (`boolean.py` — Milestone M3)
- **Sorted Postings Merges:** Explicit two-pointer algorithms `intersect(p1, p2)` (`AND`), `union(p1, p2)` (`OR`), and `and_not(p1, p2)` (`AND NOT`), plus `intersect_many` which orders `AND` terms by increasing document frequency (`df`).
- **Positional Phrase Search:** `phrase_search()` intersects the postings of all phrase terms, then verifies that consecutive terms appear at `p, p+1, p+2, ...` within each candidate document.
- **Recursive-Descent Parser:** Supports `AND`, `OR`, `NOT`, parentheses `(...)`, and `"quoted phrases"` with standard precedence (`NOT > AND > OR`), raising `BooleanQueryError` with a readable message on syntax errors.

### 2.5 Ranked Retrieval (`ranking.py` — Milestone M4)
Both rankers use **term-at-a-time scoring** over postings lists only and return a full permutation of all 1,400 documents (ties broken by ascending `doc_id`):

1. **TF-IDF with Cosine Similarity (`rank_tfidf`):**
   - Document and query term weight: $w_{t,x} = (1 + \log_{10} \text{tf}_{t,x}) \cdot \log_{10}(N / \text{df}_t)$
   - Score: $\text{score}(q, d) = \frac{\sum_{t \in q \cap d} w_{t,q} \cdot w_{t,d}}{\|q\|_2 \cdot \|d\|_2}$
2. **Okapi BM25 (`rank_bm25`):**
   - Parameters: $k_1 = 1.2$, $b = 0.75$.
   - IDF: $\text{idf}(t) = \max\left(0,\; \ln\frac{N - \text{df}_t + 0.5}{\text{df}_t + 0.5}\right)$. Flooring at `0.0` prevents terms occurring in $> N/2$ documents (such as `flow`, `df = 730`) from penalising matching documents.
   - Term score: $\text{idf}(t) \cdot \frac{\text{tf}_{t,d} \cdot (k_1 + 1)}{\text{tf}_{t,d} + k_1 \cdot \left(1 - b + b \cdot \frac{L_d}{L_{\text{avg}}}\right)}$

### 2.6 Improvement: Rocchio Pseudo-Relevance Feedback (`improve.py` — Milestone M6)
`rank_bm25_rocchio` performs two-stage retrieval with fixed parameters ($k = 10$, $m = 10$, $w = 0.5$):
1. Run baseline BM25 and take the top $k = 10$ documents as pseudo-relevant.
2. Compute the centroid of their L2-normalised TF-IDF vectors (Rocchio with $\gamma = 0$).
3. Select the top $m = 10$ terms not already in the original query and add each to the query with weight $w = 0.5$.
4. Re-run BM25 with the expanded weighted query.

### 2.7 Evaluation (`metrics.py` & `run_experiments.py` — Milestone M5)
Evaluates all 225 queries using:
- **P@10:** Fraction of the top 10 results that are relevant (codes `1..4`).
- **MAP:** Mean Average Precision across all 225 queries (codes `1..4`; `-1` excluded).
- **nDCG@10:** Graded DCG@10 divided by ideal DCG@10 using `GAIN = {1: 4, 2: 3, 3: 2, 4: 1}`.

---

## 3. Experimental Results

All results below were produced by `python3 run_experiments.py` on the 225 Cranfield queries (relevance codes `1..4` as relevant, `-1` excluded, BM25 $k_1 = 1.2, b = 0.75$ with negative IDF floored at `0`, empty documents `471` and `995` retained):

| Configuration | P@10 | MAP | nDCG@10 | Runtime (225 queries) |
| :--- | ---: | ---: | ---: | ---: |
| TF-IDF cosine, no stemming | 0.2044 | 0.2542 | 0.3096 | 0.39 s |
| TF-IDF cosine, Porter stemming | 0.2209 | 0.2768 | 0.3370 | 0.41 s |
| BM25, no stemming | 0.2307 | 0.2909 | 0.3557 | 0.43 s |
| BM25, Porter stemming | 0.2387 | 0.3146 | 0.3724 | 0.50 s |
| **BM25 + Rocchio PRF (`k=10, m=10, w=0.5`)** | **0.2573** | **0.3387** | **0.3895** | 1.28 s |

### Key Observations
1. **BM25 outperforms TF-IDF** across every metric (e.g., `+0.0378` MAP with stemming) due to non-linear TF saturation ($k_1 = 1.2$) and length normalisation ($b = 0.75$).
2. **Porter stemming improves both models** (`+0.0226` MAP for TF-IDF; `+0.0237` MAP for BM25) by conflating morphological variants (e.g., *flexibility/flexible*, *deviations/deviate*, *aerofoils/aerofoil*), though it occasionally hurts when distinct technical senses share a stem.
3. **Rocchio PRF improves the BM25 baseline** from MAP `0.3146` to `0.3387` (`+0.0241`), P@10 from `0.2387` to `0.2573`, and nDCG@10 from `0.3724` to `0.3895`, improving **127** queries, hurting **94**, and leaving **4** unchanged.

With only codes `1..3` counted as relevant (as in `starter.py`), MAP is 0.2442, 0.2633, 0.2758, 0.2932 and 0.3148 for the five runs; the ordering is unchanged.

---

## 4. User Interface (`app.py`)

`app.py` loads `results/index_stem.pkl` once at start-up and provides:
- **CLI mode (`python3 app.py`):** Interactive prompt supporting `bm25`, `tfidf`, `rocchio`, and `boolean` modes.
- **Web mode (`python3 app.py --web`):** Built-in HTTP server at `http://127.0.0.1:8000` with mode selection, highlighted 25-word snippets, and graceful handling of empty queries, OOV terms, empty records (`471`, `995`), and Boolean syntax errors.
