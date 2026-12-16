"""Milestone M6 improvement: Rocchio Pseudo-Relevance Feedback (PRF) over BM25.

1. Run baseline BM25 and take the top-k documents as pseudo-relevant.
2. Compute the centroid of their TF-IDF vectors (Rocchio with gamma = 0).
3. Select the top-m terms not already in the query and add them with weight w.
4. Re-run BM25 with the expanded weighted query.
"""

import math
from collections import Counter, defaultdict

from ranking import rank_bm25
from textproc import process


def _build_doc_term_lookup(index):
    """Build doc_id -> {term: tf} for fast centroid computation."""
    doc_terms = defaultdict(dict)
    for term, doc_map in index.postings.items():
        for doc_id, positions in doc_map.items():
            doc_terms[doc_id][term] = len(positions)
    return doc_terms


def rank_bm25_rocchio(query_text, index, k=10, m=10, w=0.5,
                      k1=1.2, b=0.75, doc_terms=None, return_scores=False):
    """Rank documents using BM25 + Rocchio Pseudo-Relevance Feedback."""
    q_terms = process(query_text, stop=index.stop, stem=index.stem)
    if not q_terms:
        ranked = list(index.doc_ids)
        return (ranked, {}) if return_scores else ranked

    if doc_terms is None:
        doc_terms = _build_doc_term_lookup(index)

    # Step 1: Initial BM25 retrieval
    initial_ranking = rank_bm25(query_text, index, k1=k1, b=b)
    top_docs = initial_ranking[:k]

    # Step 2: Centroid of normalised TF-IDF vectors of top-k docs
    centroid = defaultdict(float)
    for doc_id in top_docs:
        d_norm = index.tfidf_norms.get(doc_id, 0.0)
        if d_norm == 0.0:
            continue
        for term, tf in doc_terms.get(doc_id, {}).items():
            df = index.df(term)
            if df == 0:
                continue
            # Normalise by doc L2 norm so long abstracts do not dominate the centroid.
            tfidf = (1.0 + math.log10(tf)) * math.log10(index.N / df)
            centroid[term] += (tfidf / d_norm) / len(top_docs)

    # Step 3: Select top-m expansion terms not already in the query
    q_set = set(q_terms)
    candidates = [
        (term, weight) for term, weight in centroid.items()
        if term not in q_set
    ]
    candidates.sort(key=lambda x: -x[1])
    expansion_terms = candidates[:m]

    # Original query terms keep their integer TF weight; expansion terms get weight w.
    expanded_weights = dict(Counter(q_terms))
    for term, _ in expansion_terms:
        expanded_weights[term] = expanded_weights.get(term, 0.0) + w

    # Step 4: Second-pass BM25 with expanded query weights
    return rank_bm25(
        query_text, index, k1=k1, b=b,
        term_weights=expanded_weights,
        return_scores=return_scores,
    )
