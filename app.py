"""UBaSearch interactive interface (CLI and built-in Web UI).

Loads the saved index once at start-up (building it if not yet saved) and
supports:
  - Ranked search: BM25, TF-IDF cosine, and BM25 + Rocchio PRF
  - Boolean & phrase search: AND, OR, NOT, parentheses, and "quoted phrases"

Usage:
    python3 app.py          # Interactive CLI
    python3 app.py --web    # Local web interface on http://127.0.0.1:8000
"""

import argparse
import html
import re
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from boolean import BooleanQueryError, evaluate_boolean
from cranfield import load_documents
from improve import _build_doc_term_lookup, rank_bm25_rocchio
from index import InvertedIndex
from ranking import rank_bm25, rank_tfidf
from textproc import tokenize

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INDEX_PATH = BASE_DIR / "results" / "index_stem.pkl"


def load_engine():
    """Load documents and saved index once at start-up."""
    # Loading once at start-up avoids rebuilding the index on every query.
    docs = load_documents()
    doc_map = {d["id"]: d for d in docs}
    if DEFAULT_INDEX_PATH.exists():
        index = InvertedIndex.load(DEFAULT_INDEX_PATH)
    else:
        index = InvertedIndex(stop=True, stem=True).build(docs)
        index.save(DEFAULT_INDEX_PATH)
    doc_terms = _build_doc_term_lookup(index)
    return doc_map, index, doc_terms


def make_snippet(doc, query_text, window=25, highlight_html=False):
    """Extract ~25 words around the first matching query term in the abstract."""
    abstract = doc.get("W", "").strip()
    if not abstract:
        return "(no abstract)"
    words = abstract.split()
    q_tokens = set(tokenize(query_text)) - {"and", "or", "not"}

    # Centre the ~25-word snippet around the first matching query term.
    hit_idx = 0
    for i, w in enumerate(words):
        cleaned = re.sub(r"[^a-z0-9]", "", w.lower())
        if cleaned in q_tokens:
            hit_idx = i
            break

    start = max(0, hit_idx - window // 3)
    end = min(len(words), start + window)
    slice_words = words[start:end]

    formatted = []
    for w in slice_words:
        cleaned = re.sub(r"[^a-z0-9]", "", w.lower())
        if cleaned in q_tokens:
            if highlight_html:
                formatted.append(f"<mark>{html.escape(w)}</mark>")
            else:
                formatted.append(f"[{w}]")
        else:
            formatted.append(html.escape(w) if highlight_html else w)

    prefix = "... " if start > 0 else ""
    suffix = " ..." if end < len(words) else ""
    return prefix + " ".join(formatted) + suffix


def run_search(query_text, mode, doc_map, index, doc_terms, top_k=10):
    """Execute a search query and return (results_list, error_msg, elapsed_ms)."""
    q = query_text.strip()
    if not q:
        return [], "Please enter a non-empty query.", 0.0

    t0 = time.perf_counter()
    results = []

    if mode == "boolean":
        try:
            doc_ids = evaluate_boolean(q, index)
        except BooleanQueryError as exc:
            return [], f"Boolean query syntax error: {exc}", 0.0
        for doc_id in doc_ids[:top_k]:
            results.append((doc_id, None))
        total_hits = len(doc_ids)
    else:
        if mode == "tfidf":
            ranked, scores = rank_tfidf(q, index, return_scores=True)
        elif mode == "rocchio":
            ranked, scores = rank_bm25_rocchio(
                q, index, k=10, m=10, w=0.5, k1=1.2, b=0.75,
                doc_terms=doc_terms, return_scores=True,
            )
        else:
            ranked, scores = rank_bm25(
                q, index, k1=1.2, b=0.75, return_scores=True
            )
        non_zero = [d for d in ranked if scores.get(d, 0.0) > 0.0]
        total_hits = len(non_zero)
        for doc_id in non_zero[:top_k]:
            results.append((doc_id, scores[doc_id]))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not results:
        return [], f"No matching documents found ({elapsed_ms:.1f} ms).", elapsed_ms

    formatted = []
    for doc_id, score in results:
        doc = doc_map.get(doc_id, {})
        title = doc.get("T", "").strip() or "(no title)"
        formatted.append({
            "doc_id": doc_id,
            "score": score,
            "title": title,
            "doc": doc,
            "total_hits": total_hits,
        })
    return formatted, None, elapsed_ms


def cli_loop(doc_map, index, doc_terms):
    """Interactive command-line search loop."""
    print("UBaSearch CLI (loaded index: "
          f"{index.N} docs, {len(index.postings)} terms)")
    print("Modes: bm25 (default), tfidf, rocchio, boolean")
    print("Commands: :mode <name>  |  :quit\n")
    mode = "bm25"

    while True:
        try:
            raw = input(f"[{mode}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not raw:
            print("  Please enter a query (or :quit to exit).")
            continue
        if raw in (":quit", ":exit", "quit", "exit"):
            print("Goodbye.")
            break
        if raw.startswith(":mode "):
            new_mode = raw.split(None, 1)[1].lower()
            if new_mode in ("bm25", "tfidf", "rocchio", "boolean"):
                mode = new_mode
                print(f"  Switched mode to: {mode}")
            else:
                print("  Unknown mode. Choose: bm25, tfidf, rocchio, boolean")
            continue

        results, err, ms = run_search(raw, mode, doc_map, index, doc_terms)
        if err:
            print(f"  {err}\n")
            continue

        total = results[0]["total_hits"]
        print(f"  Showing top {len(results)} of {total} matching documents ({ms:.1f} ms):")
        for rank, r in enumerate(results, start=1):
            score_str = f" | score={r['score']:.4f}" if r["score"] is not None else ""
            snippet = make_snippet(r["doc"], raw, highlight_html=False)
            print(f"  {rank:2d}. [Doc {r['doc_id']}{score_str}] {r['title']}")
            print(f"      {snippet}")
        print()


def start_web(doc_map, index, doc_terms, host="127.0.0.1", port=8000):
    """Start a lightweight stdlib HTTP server for UBaSearch."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            params = urllib.parse.parse_qs(parsed.query)
            q = params.get("q", [""])[0]
            mode = params.get("mode", ["bm25"])[0]
            if mode not in ("bm25", "tfidf", "rocchio", "boolean"):
                mode = "bm25"

            body_parts = [
                "<!doctype html><html><head><meta charset='utf-8'>",
                "<title>UBaSearch — Cranfield Mini Search Engine</title>",
                "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;line-height:1.5}"
                "input[type=text]{width:65%;padding:.5rem;font-size:1rem}select,button{padding:.5rem;font-size:1rem}"
                ".item{margin:1rem 0;padding:.75rem;border:1px solid #ddd;border-radius:6px}"
                ".meta{color:#555;font-size:.9rem}mark{background:#fff3a8;padding:0 2px}</style>",
                "</head><body>",
                "<h1>UBaSearch</h1>",
                "<form method='get' action='/'>",
                f"<input type='text' name='q' value='{html.escape(q)}' placeholder='Enter query or Boolean/phrase query...'> ",
                "<select name='mode'>",
            ]
            for m_id, m_label in [
                ("bm25", "BM25 (Ranked)"),
                ("tfidf", "TF-IDF Cosine (Ranked)"),
                ("rocchio", "BM25 + Rocchio PRF"),
                ("boolean", "Boolean / Phrase"),
            ]:
                sel = " selected" if mode == m_id else ""
                body_parts.append(f"<option value='{m_id}'{sel}>{m_label}</option>")
            body_parts.append("</select> <button type='submit'>Search</button></form>")

            if "q" in params:
                results, err, ms = run_search(q, mode, doc_map, index, doc_terms)
                if err:
                    body_parts.append(f"<p><strong>{html.escape(err)}</strong></p>")
                else:
                    total = results[0]["total_hits"]
                    body_parts.append(
                        f"<p class='meta'>Showing top {len(results)} of {total} hits ({ms:.1f} ms)</p>"
                    )
                    for rank, r in enumerate(results, start=1):
                        score_str = f" &middot; score {r['score']:.4f}" if r["score"] is not None else ""
                        snip = make_snippet(r["doc"], q, highlight_html=True)
                        body_parts.append(
                            f"<div class='item'><div><strong>{rank}. {html.escape(r['title'])}</strong></div>"
                            f"<div class='meta'>Doc #{r['doc_id']}{score_str}</div>"
                            f"<div>{snip}</div></div>"
                        )
            body_parts.append("</body></html>")
            page = "\n".join(body_parts).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, format, *args):
            return

    server = HTTPServer((host, port), Handler)
    print(f"UBaSearch Web UI running at http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description="UBaSearch interactive interface")
    parser.add_argument("--web", action="store_true", help="Launch web UI instead of CLI")
    parser.add_argument("--port", type=int, default=8000, help="Web UI port (default 8000)")
    args = parser.parse_args()

    doc_map, index, doc_terms = load_engine()
    if args.web:
        start_web(doc_map, index, doc_terms, port=args.port)
    else:
        cli_loop(doc_map, index, doc_terms)


if __name__ == "__main__":
    main()
