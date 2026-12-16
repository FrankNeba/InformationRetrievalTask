"""Positional inverted index with persistence and precomputed norms.

Supports building from Cranfield documents, saving/reloading in pickle or
JSON format (converting string doc IDs back to ints for JSON), and reporting
collection statistics.
"""

import json
import math
import pickle
from collections import defaultdict
from pathlib import Path

from cranfield import doc_text
from textproc import process


class InvertedIndex:
    """Positional inverted index: term -> {doc_id: [positions]}."""

    def __init__(self, stop=True, stem=True):
        self.stop = stop
        self.stem = stem
        self.postings = {}       # term -> {doc_id: [pos, ...]}
        self.doc_ids = []        # sorted list of all doc_ids
        self.doc_lengths = {}    # doc_id -> token count
        self.tfidf_norms = {}    # doc_id -> L2 norm of tf-idf vector
        self.N = 0
        self.avg_dl = 0.0
        self.total_tokens = 0

    def build(self, docs):
        """Build the positional inverted index and precompute TF-IDF norms."""
        postings = defaultdict(dict)
        doc_lengths = {}
        doc_ids = []
        total_tokens = 0

        for doc in docs:
            doc_id = doc["id"]
            doc_ids.append(doc_id)
            # Both documents and queries must use the exact same (stop, stem) switches.
            tokens = process(doc_text(doc), stop=self.stop, stem=self.stem)
            doc_lengths[doc_id] = len(tokens)
            total_tokens += len(tokens)

            # Group token positions per document before inserting into postings.
            term_positions = defaultdict(list)
            for pos, term in enumerate(tokens):
                term_positions[term].append(pos)
            for term, positions in term_positions.items():
                postings[term][doc_id] = positions

        self.postings = dict(postings)
        self.doc_ids = sorted(doc_ids)
        self.doc_lengths = doc_lengths
        self.N = len(self.doc_ids)
        self.total_tokens = total_tokens
        self.avg_dl = (total_tokens / self.N) if self.N else 0.0
        self._compute_tfidf_norms()
        return self

    def _compute_tfidf_norms(self):
        """Precompute L2 norms of (1 + log10(tf)) * log10(N / df) doc vectors."""
        # Precomputing norms at index time avoids scanning all terms at query time.
        sq_norms = defaultdict(float)
        for term, doc_map in self.postings.items():
            df = len(doc_map)
            idf = math.log10(self.N / df) if df else 0.0
            for doc_id, positions in doc_map.items():
                w = (1.0 + math.log10(len(positions))) * idf
                sq_norms[doc_id] += w * w
        self.tfidf_norms = {
            doc_id: math.sqrt(sq_norms.get(doc_id, 0.0))
            for doc_id in self.doc_ids
        }

    def df(self, term):
        """Document frequency of a term."""
        return len(self.postings.get(term, ()))

    def tf(self, term, doc_id):
        """Term frequency of term in doc_id."""
        return len(self.postings.get(term, {}).get(doc_id, ()))

    def doc_list(self, term):
        """Sorted list of doc_ids containing term."""
        doc_map = self.postings.get(term)
        if not doc_map:
            return []
        return sorted(doc_map.keys())

    def stats(self):
        """Return summary statistics matching Table G.2."""
        vocab_size = len(self.postings)
        total_postings = sum(len(doc_map) for doc_map in self.postings.values())
        highest_term, highest_df = ("", 0)
        if self.postings:
            highest_term, doc_map = max(
                self.postings.items(), key=lambda kv: len(kv[1])
            )
            highest_df = len(doc_map)
        return {
            "vocabulary_size": vocab_size,
            "postings": total_postings,
            "tokens": self.total_tokens,
            "avg_length": self.avg_dl,
            "highest_df_term": highest_term,
            "highest_df": highest_df,
        }

    def save(self, path):
        """Save index to disk (.pkl or .json)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            payload = {
                "stop": self.stop,
                "stem": self.stem,
                "doc_ids": self.doc_ids,
                "doc_lengths": {str(k): v for k, v in self.doc_lengths.items()},
                "tfidf_norms": {str(k): v for k, v in self.tfidf_norms.items()},
                "N": self.N,
                "avg_dl": self.avg_dl,
                "total_tokens": self.total_tokens,
                "postings": {
                    term: {str(d): pos for d, pos in doc_map.items()}
                    for term, doc_map in self.postings.items()
                },
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
        else:
            with path.open("wb") as f:
                pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        """Reload an index from .pkl or .json."""
        path = Path(path)
        if path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            idx = cls(stop=payload["stop"], stem=payload["stem"])
            idx.doc_ids = payload["doc_ids"]
            # JSON serialises dict keys as strings; convert doc_id keys back to int.
            idx.doc_lengths = {int(k): v for k, v in payload["doc_lengths"].items()}
            idx.tfidf_norms = {int(k): v for k, v in payload["tfidf_norms"].items()}
            idx.N = payload["N"]
            idx.avg_dl = payload["avg_dl"]
            idx.total_tokens = payload["total_tokens"]
            idx.postings = {
                term: {int(d): pos for d, pos in doc_map.items()}
                for term, doc_map in payload["postings"].items()
            }
            return idx
        with path.open("rb") as f:
            return pickle.load(f)
