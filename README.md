# UBaSearch — Cranfield Mini Search Engine

A complete Python 3 Information Retrieval system built on the **Cranfield 1400** collection (1,400 records / 1,398 non-empty abstracts, 225 queries, 1,837 relevance judgments) for the NAHPI Information Retrieval course project.

## Requirements

- **Python 3.10+** (standard library only; `nltk` is optional — `textproc.py` automatically uses `nltk.stem.PorterStemmer` if installed and falls back to a pure-Python Porter 1980 stemmer otherwise).

## Project Structure

```
ubasearch/
  data/                  # cran.all.1400, cran.qry, cranqrel, english_stopwords.txt
  cranfield.py           # Cranfield file parser (documents, queries, qrels)
  textproc.py            # Tokenisation, stop-word removal, Porter stemming
  index.py               # Positional inverted index + pickle/JSON persistence
  boolean.py             # Boolean (AND, OR, NOT) and quoted phrase search
  ranking.py             # Custom TF-IDF cosine similarity and Okapi BM25
  improve.py             # M6: Rocchio Pseudo-Relevance Feedback over BM25
  metrics.py             # P@10, MAP, and graded nDCG@10
  run_experiments.py     # Builds indexes, runs all 225 queries, prints tables, saves CSVs
  app.py                 # Interactive CLI and built-in Web UI
  tests/test_all.py      # Unit and integration tests
  results/               # Saved indexes (.pkl / .json) and per-query AP CSVs
  SYSTEM_EXPLANATION.md  # Full technical explanation of the entire system
```

## Quick Start

### 1. Build Indexes & Run All Experiments (M1–M6)
```bash
cd ubasearch
python3 run_experiments.py
```
This builds all three index configurations, saves `results/index_nostem.pkl`, `results/index_stem.pkl`, and `results/index_stem.json`, prints the index statistics and evaluation tables, and writes per-query AP CSV files to `results/`.

### 2. Run the Test Suite
```bash
cd ubasearch
python3 -m unittest discover -s tests -v
```

### 3. Start the Search Interface
- **Command-line interface (CLI):**
  ```bash
  cd ubasearch
  python3 app.py
  ```
  Switch modes with `:mode bm25`, `:mode tfidf`, `:mode rocchio`, or `:mode boolean`, and exit with `:quit`.

- **Web interface:**
  ```bash
  cd ubasearch
  python3 app.py --web
  ```
  Then open `http://127.0.0.1:8000` in your browser.

## Acknowledgements

- `cranfield.py` (`parse_cranfield`, `load_documents`, `load_queries`, `parse_qrels`) and `metrics.py` (`precision_at_k`, `average_precision`, `ndcg_at_k`) are adapted from `starter.py` provided in the course's Cranfield Collection pack (University of Glasgow Cranfield 1400 test collection).
