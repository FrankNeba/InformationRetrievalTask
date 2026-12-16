"""Ranked retrieval models: TF-IDF with cosine similarity and Okapi BM25.

Both rankers use term-at-a-time scoring over postings lists only and return
a full ranked list of all documents in the collection (with ties broken by
document ID).
"""

import math
from collections import Counter, defaultdict

from textproc import process


def _full_ranking(scores, doc_ids):
    """Return all doc_ids sorted by (-score, doc_id), plus score dict."""
    # TREC/Cranfield MAP requires a full ranked list of all 1,400 docs;
    # documents with no matching query terms receive score 0.0 at the end.
    ranked_ids = sorted(
        doc_ids,
        key=lambda d: (-scores.get(d, 0.0), d),
    )
    return ranked_ids


def rank_tfidf(query_text, index, return_scores=False):
    """Rank all documents using lnc/ltc-style TF-IDF cosine similarity.

    Term weight in both document and query: (1 + log10(tf)) * log10(N / df).
    """
    q_terms = process(query_text, stop=index.stop, stem=index.stem)
    if not q_terms:
        ranked = list(index.doc_ids)
        return (ranked, {}) if return_scores else ranked

    q_tf = Counter(q_terms)
    q_weights = {}
    q_sq_norm = 0.0
    for term, tf in q_tf.items():
        df = index.df(term)
        if df == 0:
            continue
        w = (1.0 + math.log10(tf)) * math.log10(index.N / df)
        q_weights[term] = w
        q_sq_norm += w * w

    if q_sq_norm == 0.0:
        ranked = list(index.doc_ids)
        return (ranked, {}) if return_scores else ranked

    q_norm = math.sqrt(q_sq_norm)
    dots = defaultdict(float)

    # Term-at-a-time accumulation over postings only (never scan all 1,400 docs).
    for term, qw in q_weights.items():
        doc_map = index.postings[term]
        idf = math.log10(index.N / len(doc_map))
        for doc_id, positions in doc_map.items():
            dw = (1.0 + math.log10(len(positions))) * idf
            dots[doc_id] += qw * dw

    # Normalise dot products into cosine similarity using precomputed doc norms.
    scores = {}
    for doc_id, dot in dots.items():
        d_norm = index.tfidf_norms.get(doc_id, 0.0)
        if d_norm > 0.0:
            scores[doc_id] = dot / (d_norm * q_norm)

    ranked = _full_ranking(scores, index.doc_ids)
    return (ranked, scores) if return_scores else ranked


def rank_bm25(query_text, index, k1=1.2, b=0.75, floor_idf=True,
              term_weights=None, return_scores=False):
    """Rank all documents using Okapi BM25.

    Args:
        query_text: Raw query string (ignored if term_weights is provided).
        index: Built InvertedIndex.
        k1: Term-frequency saturation parameter (default 1.2).
        b: Document-length normalisation parameter (default 0.75).
        floor_idf: If True, floor negative IDF at 0.0 for terms in > N/2 docs.
        term_weights: Optional dict {term: weight} for weighted/expanded queries.
        return_scores: If True, return (ranked_doc_ids, scores_dict).
    """
    if term_weights is None:
        q_terms = process(query_text, stop=index.stop, stem=index.stem)
        if not q_terms:
            ranked = list(index.doc_ids)
            return (ranked, {}) if return_scores else ranked
        term_weights = Counter(q_terms)

    scores = defaultdict(float)
    avg_dl = index.avg_dl if index.avg_dl > 0 else 1.0

    for term, q_weight in term_weights.items():
        doc_map = index.postings.get(term)
        if not doc_map:
            continue
        df = len(doc_map)
        idf = math.log((index.N - df + 0.5) / (df + 0.5))
        # Floor negative IDF at 0 so common terms (e.g. 'flow', df > N/2)
        # do not penalise matching documents.
        if floor_idf and idf < 0.0:
            idf = 0.0
        if idf == 0.0:
            continue

        for doc_id, positions in doc_map.items():
            tf = len(positions)
            dl = index.doc_lengths[doc_id]
            # Length normalisation relative to average document length.
            norm = 1.0 - b + b * (dl / avg_dl)
            denom = tf + k1 * norm
            tf_part = (tf * (k1 + 1.0)) / denom if denom > 0 else 0.0
            scores[doc_id] += q_weight * idf * tf_part

    ranked = _full_ranking(scores, index.doc_ids)
    return (ranked, dict(scores)) if return_scores else ranked
