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
from textproc import process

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
    # Stop words (including and/or/not) are never highlighted.
    q_tokens = set(process(query_text, stem=False))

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
    """Start a lightweight stdlib HTTP server with an advanced IR dashboard."""
    idx_stats = index.stats()
    benchmark_rows = [
        ("TF-IDF Cosine (no stem)", "0.2044", "0.2542", "0.3096"),
        ("TF-IDF Cosine (stemmed)", "0.2209", "0.2768", "0.3370"),
        ("BM25 (no stem)", "0.2307", "0.2909", "0.3557"),
        ("BM25 (stemmed)", "0.2387", "0.3146", "0.3724"),
        ("BM25 + Rocchio PRF", "0.2573", "0.3387", "0.3895"),
    ]
    presets = [
        ("Ranked: Similarity Laws", "bm25", "what similarity laws must be obeyed when constructing aeroelastic models"),
        ("Rocchio: Heated Aircraft", "rocchio", "structural and aeroelastic problems associated with flight of high speed aircraft"),
        ("Phrase: Heat Transfer", "boolean", '"heat transfer"'),
        ("Boolean: Boundary Layer", "boolean", '"boundary layer" AND NOT laminar'),
    ]

    css = """
    :root {
      --bg: #f4f6f8;
      --surface: #ffffff;
      --surface-alt: #f8fafc;
      --header: #111827;
      --border: #d8dee6;
      --text: #111827;
      --muted: #52606d;
      --accent: #1d4ed8;
      --accent-hover: #1e40af;
      --accent-soft: #eff6ff;
      --mark: #fef08a;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: var(--sans);
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .topbar {
      background: var(--header);
      color: #ffffff;
      border-bottom: 3px solid var(--accent);
      padding: 0.9rem 1.5rem;
    }
    .topbar-inner {
      max-width: 1240px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
    }
    .brand-title {
      font-size: 1.25rem;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .brand-sub {
      font-size: 0.82rem;
      color: #9ca3af;
    }
    .status-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
    }
    .pill {
      background: #1f2937;
      border: 1px solid #374151;
      color: #e5e7eb;
      font-size: 0.78rem;
      font-family: var(--mono);
      padding: 0.25rem 0.55rem;
      border-radius: 4px;
    }
    .container {
      max-width: 1240px;
      margin: 1.25rem auto 2.5rem;
      padding: 0 1.25rem;
      display: grid;
      grid-template-columns: minmax(0, 1fr) 340px;
      gap: 1.25rem;
      align-items: start;
    }
    @media (max-width: 920px) {
      .container { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 1rem 1.15rem;
      margin-bottom: 1rem;
    }
    .search-form {
      display: grid;
      grid-template-columns: 1fr auto auto auto;
      gap: 0.5rem;
    }
    @media (max-width: 720px) {
      .search-form { grid-template-columns: 1fr; }
    }
    input[type="text"], select {
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 0.6rem 0.75rem;
      font-size: 0.95rem;
      background: #ffffff;
      color: var(--text);
    }
    input[type="text"]:focus, select:focus {
      outline: 2px solid var(--accent);
      outline-offset: -1px;
    }
    button.btn-primary {
      background: var(--accent);
      color: #ffffff;
      border: 1px solid var(--accent);
      border-radius: 4px;
      padding: 0.6rem 1.1rem;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
    }
    button.btn-primary:hover { background: var(--accent-hover); }
    .presets {
      margin-top: 0.75rem;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.45rem;
      font-size: 0.8rem;
      color: var(--muted);
    }
    .preset-link {
      text-decoration: none;
      color: var(--accent);
      background: var(--accent-soft);
      border: 1px solid #bfdbfe;
      padding: 0.2rem 0.5rem;
      border-radius: 4px;
      font-size: 0.78rem;
    }
    .preset-link:hover { background: #dbeafe; }
    .results-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.5rem;
      padding-bottom: 0.65rem;
      margin-bottom: 0.85rem;
      border-bottom: 1px solid var(--border);
      font-size: 0.88rem;
      color: var(--muted);
    }
    .result-item {
      border: 1px solid var(--border);
      border-left: 4px solid var(--accent);
      border-radius: 4px;
      padding: 0.85rem 1rem;
      margin-bottom: 0.75rem;
      background: var(--surface);
    }
    .result-top {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 0.75rem;
    }
    .result-title {
      font-size: 1.02rem;
      font-weight: 600;
      color: var(--text);
      margin-bottom: 0.2rem;
    }
    .rank-tag {
      display: inline-block;
      background: var(--header);
      color: #ffffff;
      font-family: var(--mono);
      font-size: 0.75rem;
      padding: 0.1rem 0.4rem;
      border-radius: 3px;
      margin-right: 0.4rem;
    }
    .score-box {
      text-align: right;
      min-width: 96px;
      font-family: var(--mono);
      font-size: 0.78rem;
      color: var(--muted);
    }
    .score-bar-bg {
      height: 5px;
      background: #e5e7eb;
      border-radius: 2px;
      margin-top: 0.25rem;
      overflow: hidden;
    }
    .score-bar-fill {
      height: 100%;
      background: var(--accent);
    }
    .result-meta {
      font-size: 0.8rem;
      color: var(--muted);
      margin-bottom: 0.45rem;
      font-family: var(--mono);
    }
    .snippet {
      font-size: 0.92rem;
      color: #1f2937;
    }
    mark {
      background: var(--mark);
      color: #111827;
      padding: 0 2px;
      border-radius: 2px;
      font-weight: 600;
    }
    details.full-abs {
      margin-top: 0.5rem;
      font-size: 0.85rem;
      color: var(--muted);
    }
    details.full-abs summary {
      cursor: pointer;
      color: var(--accent);
      font-weight: 500;
    }
    details.full-abs p {
      margin: 0.45rem 0 0;
      padding: 0.6rem;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 4px;
      color: var(--text);
    }
    .side-title {
      font-size: 0.82rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin: 0 0 0.6rem;
      padding-bottom: 0.4rem;
      border-bottom: 1px solid var(--border);
    }
    .kv-grid {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 0.35rem 0.5rem;
      font-size: 0.85rem;
    }
    .kv-val {
      font-family: var(--mono);
      font-weight: 600;
    }
    .token-list {
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem;
      margin-top: 0.4rem;
    }
    .token-chip {
      font-family: var(--mono);
      font-size: 0.78rem;
      background: var(--accent-soft);
      border: 1px solid #bfdbfe;
      color: #1e3a8a;
      padding: 0.15rem 0.45rem;
      border-radius: 3px;
    }
    table.bench {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.78rem;
    }
    table.bench th, table.bench td {
      padding: 0.35rem 0.25rem;
      border-bottom: 1px solid var(--border);
      text-align: right;
    }
    table.bench th:first-child, table.bench td:first-child {
      text-align: left;
    }
    table.bench tr.active-row {
      background: var(--accent-soft);
      font-weight: 600;
    }
    .alert {
      padding: 0.75rem 0.9rem;
      border-radius: 4px;
      background: #fef2f2;
      border: 1px solid #fecaca;
      color: #991b1b;
      font-size: 0.9rem;
    }
    .syntax-list {
      margin: 0;
      padding-left: 1.1rem;
      font-size: 0.82rem;
      color: var(--muted);
    }
    .syntax-list code {
      font-family: var(--mono);
      color: var(--text);
      background: var(--surface-alt);
      padding: 0.05rem 0.25rem;
      border: 1px solid var(--border);
      border-radius: 3px;
    }
    """

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            params = urllib.parse.parse_qs(parsed.query)
            q = params.get("q", [""])[0]
            mode = params.get("mode", ["bm25"])[0]
            if mode not in ("bm25", "tfidf", "rocchio", "boolean"):
                mode = "bm25"
            try:
                top_k = int(params.get("k", ["10"])[0])
            except ValueError:
                top_k = 10
            if top_k not in (10, 20, 50):
                top_k = 10

            processed_tokens = process(q, stop=index.stop, stem=index.stem) if q.strip() else []

            body = [
                "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
                "<meta name='viewport' content='width=device-width, initial-scale=1'>",
                "<title>UBaSearch — Cranfield IR Dashboard</title>",
                f"<style>{css}</style></head><body>",
                "<header class='topbar'><div class='topbar-inner'>",
                "<div><div class='brand-title'>UBaSearch</div>"
                "<div class='brand-sub'>Cranfield 1400 Information Retrieval Dashboard</div></div>",
                "<div class='status-strip'>"
                f"<span class='pill'>DOCS: {index.N}</span>"
                f"<span class='pill'>VOCAB: {idx_stats['vocabulary_size']}</span>"
                f"<span class='pill'>POSTINGS: {idx_stats['postings']}</span>"
                f"<span class='pill'>STEMMING: {'ON' if index.stem else 'OFF'}</span>"
                "</div></div></header>",
                "<main class='container'>",
                "<section>",
                "<div class='card'>",
                "<form class='search-form' method='get' action='/'>",
                f"<input type='text' name='q' value='{html.escape(q)}' placeholder='Enter natural-language, Boolean (AND/OR/NOT), or &quot;phrase&quot; query...'>",
                "<select name='mode' aria-label='Retrieval model'>",
            ]
            for m_id, m_label in [
                ("bm25", "BM25 (k1=1.2, b=0.75)"),
                ("tfidf", "TF-IDF Cosine"),
                ("rocchio", "BM25 + Rocchio PRF"),
                ("boolean", "Boolean / Phrase"),
            ]:
                sel = " selected" if mode == m_id else ""
                body.append(f"<option value='{m_id}'{sel}>{m_label}</option>")
            body.append("</select><select name='k' aria-label='Results count'>")
            for k_val in (10, 20, 50):
                sel = " selected" if top_k == k_val else ""
                body.append(f"<option value='{k_val}'{sel}>Top {k_val}</option>")
            body.append("</select><button class='btn-primary' type='submit'>Search</button></form>")

            body.append("<div class='presets'><span>Sample queries:</span>")
            for label, p_mode, p_q in presets:
                href = "/?" + urllib.parse.urlencode({"q": p_q, "mode": p_mode, "k": top_k})
                body.append(f"<a class='preset-link' href='{href}'>{html.escape(label)}</a>")
            body.append("</div></div>")

            if "q" in params:
                results, err, ms = run_search(q, mode, doc_map, index, doc_terms, top_k=top_k)
                body.append("<div class='card'>")
                if err:
                    body.append(f"<div class='alert'>{html.escape(err)}</div>")
                else:
                    total = results[0]["total_hits"]
                    max_score = max((r["score"] for r in results if r["score"] is not None), default=1.0) or 1.0
                    body.append(
                        "<div class='results-header'>"
                        f"<span>Showing top <strong>{len(results)}</strong> of <strong>{total}</strong> matching documents</span>"
                        f"<span>Mode: <strong>{html.escape(mode.upper())}</strong> &middot; {ms:.2f} ms</span>"
                        "</div>"
                    )
                    for rank, r in enumerate(results, start=1):
                        doc = r["doc"]
                        author = doc.get("A", "").strip() or "Unknown author"
                        source = doc.get("B", "").strip() or "No source"
                        abstract = doc.get("W", "").strip() or "(no abstract)"
                        snip = make_snippet(doc, q, highlight_html=True)

                        score_html = ""
                        if r["score"] is not None:
                            pct = min(100, max(4, int((r["score"] / max_score) * 100)))
                            score_html = (
                                "<div class='score-box'>"
                                f"<div>{r['score']:.4f}</div>"
                                f"<div class='score-bar-bg'><div class='score-bar-fill' style='width:{pct}%'></div></div>"
                                "</div>"
                            )

                        body.append(
                            "<article class='result-item'>"
                            "<div class='result-top'>"
                            f"<div class='result-title'><span class='rank-tag'>#{rank}</span>{html.escape(r['title'])}</div>"
                            f"{score_html}"
                            "</div>"
                            f"<div class='result-meta'>Doc #{r['doc_id']} &middot; {html.escape(author)} &middot; {html.escape(source)}</div>"
                            f"<div class='snippet'>{snip}</div>"
                            f"<details class='full-abs'><summary>View full abstract</summary><p>{html.escape(abstract)}</p></details>"
                            "</article>"
                        )
                body.append("</div>")
            else:
                body.append(
                    "<div class='card'>"
                    "<h3 class='side-title'>Ready to Search</h3>"
                    "<p style='margin:0;color:var(--muted);font-size:0.92rem;'>"
                    "Enter a query above or click one of the sample queries to test BM25, TF-IDF cosine, "
                    "Rocchio pseudo-relevance feedback, or Boolean and quoted phrase search against the Cranfield 1400 index."
                    "</p></div>"
                )

            body.append("</section><aside>")

            # Query pipeline inspector
            body.append("<div class='card'><h3 class='side-title'>Query Pipeline Inspector</h3>")
            if processed_tokens:
                chips = "".join(f"<span class='token-chip'>{html.escape(t)}</span>" for t in processed_tokens)
                body.append(
                    f"<div style='font-size:0.82rem;color:var(--muted);'>Index terms ({len(processed_tokens)}):</div>"
                    f"<div class='token-list'>{chips}</div>"
                )
            else:
                body.append("<div style='font-size:0.82rem;color:var(--muted);'>Run a query to inspect its tokenised and stemmed index terms.</div>")
            body.append("</div>")

            # Index & Model parameters
            body.append(
                "<div class='card'><h3 class='side-title'>Index &amp; Model Configuration</h3>"
                "<div class='kv-grid'>"
                f"<span>Documents (N)</span><span class='kv-val'>{index.N}</span>"
                f"<span>Avg Doc Length</span><span class='kv-val'>{index.avg_dl:.1f}</span>"
                f"<span>Total Tokens</span><span class='kv-val'>{index.total_tokens}</span>"
                "<span>BM25 Parameters</span><span class='kv-val'>k1=1.2, b=0.75</span>"
                "<span>Rocchio PRF</span><span class='kv-val'>k=10, m=10, w=0.5</span>"
                "</div></div>"
            )

            # Benchmark table
            body.append(
                "<div class='card'><h3 class='side-title'>Cranfield 225-Query Benchmark</h3>"
                "<table class='bench'><thead><tr><th>Model</th><th>P@10</th><th>MAP</th><th>nDCG@10</th></tr></thead><tbody>"
            )
            for name, p10, map_v, ndcg_v in benchmark_rows:
                cls_attr = " class='active-row'" if (
                    (mode == "bm25" and name == "BM25 (stemmed)")
                    or (mode == "tfidf" and name == "TF-IDF Cosine (stemmed)")
                    or (mode == "rocchio" and name == "BM25 + Rocchio PRF")
                ) else ""
                body.append(f"<tr{cls_attr}><td>{name}</td><td>{p10}</td><td>{map_v}</td><td>{ndcg_v}</td></tr>")
            body.append("</tbody></table></div>")

            # Boolean syntax reference
            body.append(
                "<div class='card'><h3 class='side-title'>Boolean &amp; Phrase Syntax</h3>"
                "<ul class='syntax-list'>"
                "<li><code>term1 AND term2</code> — both terms required</li>"
                "<li><code>term1 OR term2</code> — either term matches</li>"
                "<li><code>NOT term</code> or <code>a AND NOT b</code> — exclusion</li>"
                "<li><code>&quot;exact phrase&quot;</code> — consecutive positions</li>"
                "<li><code>(a OR b) AND c</code> — grouped precedence</li>"
                "</ul></div>"
            )

            body.append("</aside></main></body></html>")
            page = "\n".join(body).encode("utf-8")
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
