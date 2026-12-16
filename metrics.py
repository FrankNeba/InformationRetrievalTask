"""Evaluation metrics: P@10, Average Precision (MAP), and graded nDCG@10.

Follows starter.py and Lecture 8:
- Relevance codes 1, 2, 3, 4 are counted as relevant for binary metrics
  (P@10, MAP); code -1 is excluded.
- nDCG@10 uses graded gains {1: 4, 2: 3, 3: 2, 4: 1}, with -1 / unjudged = 0.
"""

import math

RELEVANT_CODES = (1, 2, 3, 4)
GAIN = {1: 4, 2: 3, 3: 2, 4: 1}


def relevant_set(judgments, max_code=4):
    """Return set of relevant doc_ids from {doc_id: code} for 1 <= code <= max_code."""
    return {d for d, code in judgments.items() if 1 <= code <= max_code}


def precision_at_k(ranking, relevant, k=10):
    """Precision in the top-k ranked documents."""
    if k <= 0:
        return 0.0
    hits = sum(1 for d in ranking[:k] if d in relevant)
    return hits / k


def average_precision(ranking, relevant):
    """Mean of precisions at each rank containing a relevant document."""
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def dcg(gains):
    """Discounted Cumulative Gain."""
    return sum(g / math.log2(rank + 1) for rank, g in enumerate(gains, start=1))


def ndcg_at_k(ranking, judgments, k=10):
    """Graded nDCG@k using GAIN = {1: 4, 2: 3, 3: 2, 4: 1}."""
    # Cleverdon codes run in reverse (1 = best, 4 = minimum interest), so GAIN
    # maps 1->4, 2->3, 3->2, 4->1; -1 and unjudged docs get 0.
    gains = [GAIN.get(judgments.get(d, 0), 0) for d in ranking[:k]]
    ideal = sorted((GAIN.get(c, 0) for c in judgments.values()), reverse=True)[:k]
    best = dcg(ideal)
    return dcg(gains) / best if best else 0.0


def evaluate_queries(queries, qrels, rank_fn, max_code=4):
    """Evaluate a ranking function over all queries.

    Returns:
        (summary_dict, per_query_list) where summary_dict has P@10, MAP, nDCG@10
        and per_query_list has per-query metrics for CSV export & error analysis.
    """
    per_query = []
    for q in queries:
        qid = q["qid"]
        judgments = qrels.get(qid, {})
        rel = relevant_set(judgments, max_code=max_code)
        ranking = rank_fn(q["W"])
        p10 = precision_at_k(ranking, rel, 10)
        ap = average_precision(ranking, rel)
        ndcg10 = ndcg_at_k(ranking, judgments, 10)
        per_query.append({
            "qid": qid,
            "orig_id": q["id"],
            "query": q["W"],
            "p10": p10,
            "ap": ap,
            "ndcg10": ndcg10,
        })

    n = len(queries)
    summary = {
        "P@10": sum(r["p10"] for r in per_query) / n if n else 0.0,
        "MAP": sum(r["ap"] for r in per_query) / n if n else 0.0,
        "nDCG@10": sum(r["ndcg10"] for r in per_query) / n if n else 0.0,
    }
    return summary, per_query
