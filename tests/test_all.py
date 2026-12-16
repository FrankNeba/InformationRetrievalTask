"""Unit and integration tests for UBaSearch (M1-M6 + UI)."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import make_snippet, run_search
from boolean import BooleanQueryError, evaluate_boolean
from cranfield import doc_text, load_documents, load_queries, parse_qrels
from index import InvertedIndex
from metrics import average_precision, ndcg_at_k, precision_at_k
from ranking import rank_bm25, rank_tfidf


class TestUBaSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = load_documents()
        cls.queries = load_queries()
        cls.qrels = parse_qrels()
        cls.idx_raw = InvertedIndex(stop=False, stem=False).build(cls.docs)
        cls.idx_stem = InvertedIndex(stop=True, stem=True).build(cls.docs)
        cls.doc_map = {d["id"]: d for d in cls.docs}

    def test_collection_counts(self):
        self.assertEqual(len(self.docs), 1400)
        self.assertEqual(len(self.queries), 225)
        self.assertEqual(len(self.qrels), 225)
        self.assertEqual(doc_text(self.doc_map[471]), "")
        self.assertEqual(doc_text(self.doc_map[995]), "")

    def test_index_stats_plain(self):
        s = self.idx_raw.stats()
        self.assertEqual(s["vocabulary_size"], 7467)
        self.assertEqual(s["postings"], 122680)
        self.assertEqual(s["tokens"], 242776)
        self.assertEqual(s["highest_df_term"], "of")
        self.assertEqual(s["highest_df"], 1394)

    def test_save_and_reload_pickle_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkl_path = Path(tmp) / "idx.pkl"
            json_path = Path(tmp) / "idx.json"
            self.idx_stem.save(pkl_path)
            self.idx_stem.save(json_path)

            idx_p = InvertedIndex.load(pkl_path)
            idx_j = InvertedIndex.load(json_path)

            q = self.queries[0]["W"]
            r_orig = rank_bm25(q, self.idx_stem)[:10]
            self.assertEqual(r_orig, rank_bm25(q, idx_p)[:10])
            self.assertEqual(r_orig, rank_bm25(q, idx_j)[:10])

    def test_boolean_and_phrase_table_g3(self):
        expected = [
            ("boundary", 458),
            ("layer", 397),
            ("boundary AND layer", 358),
            ("boundary OR layer", 497),
            ("boundary AND NOT layer", 100),
            ('"heat transfer"', 180),
            ("heat AND transfer", 183),
            ("supersonic OR hypersonic", 408),
            ("NOT flow", 698),
            ('"boundary layer"', 352),
            ('"mach number"', 300),
            ('"boundary layer" AND NOT laminar', 173),
        ]
        for query_str, count in expected:
            with self.subTest(query=query_str):
                self.assertEqual(len(evaluate_boolean(query_str, self.idx_raw)), count)
        self.assertEqual(
            evaluate_boolean('"heat transfer"', self.idx_raw)[:5],
            [12, 21, 22, 23, 24],
        )

    def test_boolean_syntax_errors(self):
        with self.assertRaises(BooleanQueryError):
            evaluate_boolean("", self.idx_raw)
        with self.assertRaises(BooleanQueryError):
            evaluate_boolean('"unclosed phrase', self.idx_raw)
        with self.assertRaises(BooleanQueryError):
            evaluate_boolean("boundary AND", self.idx_raw)

    def test_rankers_return_full_permutation(self):
        q = self.queries[0]["W"]
        r_tfidf = rank_tfidf(q, self.idx_stem)
        r_bm25 = rank_bm25(q, self.idx_stem)
        self.assertEqual(len(r_tfidf), 1400)
        self.assertEqual(len(r_bm25), 1400)
        self.assertEqual(set(r_tfidf), set(range(1, 1401)))
        self.assertEqual(set(r_bm25), set(range(1, 1401)))

    def test_metrics_known_values(self):
        ranking = [2, 1, 3, 4]
        relevant = {1, 2}
        self.assertAlmostEqual(precision_at_k(ranking, relevant, k=2), 1.0)
        self.assertAlmostEqual(average_precision(ranking, relevant), 1.0)
        judgments = {2: 1, 1: 2}
        self.assertAlmostEqual(ndcg_at_k(ranking, judgments, k=4), 1.0)

    def test_ui_edge_cases(self):
        res, err, _ = run_search("", "bm25", self.doc_map, self.idx_stem, {})
        self.assertEqual(res, [])
        self.assertIsNotNone(err)

        res, err, _ = run_search("xyzzyunknownterm123", "bm25", self.doc_map, self.idx_stem, {})
        self.assertEqual(res, [])
        self.assertIsNotNone(err)

        res, err, _ = run_search("boundary AND", "boolean", self.doc_map, self.idx_stem, {})
        self.assertEqual(res, [])
        self.assertIsNotNone(err)

        # Empty doc 471 snippet should not crash
        self.assertEqual(make_snippet(self.doc_map[471], "flow"), "(no abstract)")


if __name__ == "__main__":
    unittest.main()
