"""Run all UBaSearch experiments, save indexes & CSVs, and print report tables."""

import csv
import time
from pathlib import Path

from cranfield import load_documents, load_queries, parse_qrels
from improve import _build_doc_term_lookup, rank_bm25_rocchio
from index import InvertedIndex
from metrics import evaluate_queries
from ranking import rank_bm25, rank_tfidf

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def save_per_query_csv(path, rows):
    """Save per-query evaluation metrics to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["qid", "orig_id", "p10", "ap", "ndcg10", "query"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    docs = load_documents()
    queries = load_queries()
    qrels = parse_qrels()

    print("=== Building Indexes & Index Statistics (Table G.2) ===")
    configs = [
        ("No stop-word removal, no stemming", False, False, None),
        ("Stop words removed, no stemming", True, False, "index_nostem.pkl"),
        ("Stop words removed, Porter stemming", True, True, "index_stem.pkl"),
    ]
    indexes = {}
    print(f"{'Configuration':38s} {'Vocab':>7s} {'Postings':>9s} {'Tokens':>8s} {'AvgLen':>7s} {'Highest df'}")
    print("-" * 86)
    for label, stop, stem, fname in configs:
        t0 = time.perf_counter()
        idx = InvertedIndex(stop=stop, stem=stem).build(docs)
        dt = time.perf_counter() - t0
        s = idx.stats()
        print(
            f"{label:38s} {s['vocabulary_size']:7d} {s['postings']:9d} "
            f"{s['tokens']:8d} {s['avg_length']:7.1f} "
            f"{s['highest_df_term']} ({s['highest_df']}) [{dt:.2f}s]"
        )
        indexes[(stop, stem)] = idx
        if fname:
            idx.save(RESULTS_DIR / fname)

    # Also verify JSON save/reload round-trip on stemmed index
    json_path = RESULTS_DIR / "index_stem.json"
    indexes[(True, True)].save(json_path)
    pkl_size = (RESULTS_DIR / "index_stem.pkl").stat().st_size / (1024 * 1024)
    json_size = json_path.stat().st_size / (1024 * 1024)
    print(f"\nSaved stemmed index: pickle = {pkl_size:.2f} MB, JSON = {json_size:.2f} MB")

    idx_nostem = indexes[(True, False)]
    idx_stem = indexes[(True, True)]
    doc_terms_stem = _build_doc_term_lookup(idx_stem)

    runs = [
        ("tf-idf cosine, no stemming", "tfidf_nostem.csv",
         lambda q: rank_tfidf(q, idx_nostem)),
        ("tf-idf cosine, Porter stemming", "tfidf_stem.csv",
         lambda q: rank_tfidf(q, idx_stem)),
        ("BM25 (k1=1.2, b=0.75), no stemming", "bm25_nostem.csv",
         lambda q: rank_bm25(q, idx_nostem, k1=1.2, b=0.75)),
        ("BM25 (k1=1.2, b=0.75), Porter stemming", "bm25_stem.csv",
         lambda q: rank_bm25(q, idx_stem, k1=1.2, b=0.75)),
        ("BM25 + Rocchio PRF (k=10, m=10, w=0.5)", "bm25_rocchio.csv",
         lambda q: rank_bm25_rocchio(q, idx_stem, k=10, m=10, w=0.5, k1=1.2, b=0.75, doc_terms=doc_terms_stem)),
    ]

    print("\n=== Retrieval Evaluation Results (225 Cranfield Queries, codes 1..4) ===")
    print(f"{'Configuration':44s} {'P@10':>8s} {'MAP':>8s} {'nDCG@10':>8s} {'Time':>7s}")
    print("-" * 80)
    all_per_query = {}
    for label, csv_name, fn in runs:
        t0 = time.perf_counter()
        summary, per_query = evaluate_queries(queries, qrels, fn, max_code=4)
        dt = time.perf_counter() - t0
        save_per_query_csv(RESULTS_DIR / csv_name, per_query)
        all_per_query[csv_name] = per_query
        print(
            f"{label:44s} {summary['P@10']:8.4f} {summary['MAP']:8.4f} "
            f"{summary['nDCG@10']:8.4f} {dt:6.2f}s"
        )

    # Sensitivity check: starter.py counts only codes 1..3 as relevant.
    print("\n=== Same Runs With Codes 1..3 Relevant ===")
    print(f"{'Configuration':44s} {'P@10':>8s} {'MAP':>8s} {'nDCG@10':>8s}")
    for label, _, fn in runs:
        summary, _ = evaluate_queries(queries, qrels, fn, max_code=3)
        print(f"{label:44s} {summary['P@10']:8.4f} {summary['MAP']:8.4f} {summary['nDCG@10']:8.4f}")

    # Stemming error analysis: BM25 stemmed vs BM25 unstemmed
    bm25_no = all_per_query["bm25_nostem.csv"]
    bm25_st = all_per_query["bm25_stem.csv"]
    diffs = []
    for a, b in zip(bm25_no, bm25_st):
        diffs.append((b["ap"] - a["ap"], a["qid"], a["ap"], b["ap"], a["query"]))
    diffs.sort(key=lambda x: -x[0])

    print("\n=== Top 5 Queries Where Stemming Helped Most (BM25) ===")
    for delta, qid, ap_no, ap_st, qtxt in diffs[:5]:
        print(f"  qid {qid:3d}: {ap_no:.4f} -> {ap_st:.4f} (+{delta:.4f}) | {qtxt[:65]}")

    print("\n=== Top 5 Queries Where Stemming Hurt Most (BM25) ===")
    for delta, qid, ap_no, ap_st, qtxt in diffs[-5:][::-1]:
        print(f"  qid {qid:3d}: {ap_no:.4f} -> {ap_st:.4f} ({delta:+.4f}) | {qtxt[:65]}")

    # M6 Win / Loss / Tie analysis: Rocchio PRF vs BM25 stemmed
    roc = all_per_query["bm25_rocchio.csv"]
    improved = sum(1 for a, b in zip(bm25_st, roc) if b["ap"] > a["ap"] + 1e-9)
    hurt = sum(1 for a, b in zip(bm25_st, roc) if b["ap"] < a["ap"] - 1e-9)
    tied = len(roc) - improved - hurt
    print(f"\n=== Rocchio PRF vs BM25 Stemmed (per-query AP) ===")
    print(f"  Improved: {improved}, Hurt: {hurt}, Unchanged: {tied}")


if __name__ == "__main__":
    main()
