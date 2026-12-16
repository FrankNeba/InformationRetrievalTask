"""Cranfield 1400 collection reader.

Adapted from starter.py (UBaSearch project pack) to parse cran.all.1400,
cran.qry, and cranqrel while preserving sequential query IDs (1..225),
empty records (471 and 995), and graded relevance codes.
"""

import re
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


def parse_cranfield(text):
    """Split a .I/.T/.A/.B/.W Cranfield file into a list of record dicts."""
    records = []
    for block in re.split(r"^\.I ", text, flags=re.M)[1:]:
        # First element before '.I ' is empty, so skip [1:]; line 0 is the record ID.
        lines = block.split("\n")
        record, field = {"id": int(lines[0])}, None
        for line in lines[1:]:
            if re.match(r"^\.[TABW]$", line.strip()):
                # Switch active field whenever a .T, .A, .B, or .W marker appears.
                field = line.strip()[1]
                record[field] = ""
            elif field:
                # Join multi-line field text with spaces.
                record[field] += line.strip() + " "
        for f in "TABW":
            if f in record:
                record[f] = record[f].strip()
        records.append(record)
    return records


def load_documents(path=DATA_DIR / "cran.all.1400"):
    """Load all 1,400 Cranfield document records (including empty 471 and 995)."""
    return parse_cranfield(Path(path).read_text(encoding="utf-8", errors="replace"))


def load_queries(path=DATA_DIR / "cran.qry"):
    """Load the 225 Cranfield queries and assign sequential qid (1..225).

    cran.qry .I numbers are non-consecutive (001, 002, 004, ... 365), whereas
    cranqrel numbers queries 1..225 in file order.
    """
    queries = parse_cranfield(Path(path).read_text(encoding="utf-8", errors="replace"))
    for qid, query in enumerate(queries, start=1):
        query["qid"] = qid
    return queries


def parse_qrels(path=DATA_DIR / "cranqrel"):
    """Return {qid: {doc_id: code}} keeping all relevance codes intact."""
    qrels = defaultdict(dict)
    for line in Path(path).read_text(encoding="utf-8").strip().split("\n"):
        parts = line.split()
        if len(parts) != 3:
            continue
        qid, doc_id, code = int(parts[0]), int(parts[1]), int(parts[2])
        qrels[qid][doc_id] = code
    return qrels


def doc_text(doc):
    """Return combined title (.T) and abstract (.W) text for a document."""
    # Use .get() because docs 471 and 995 have empty .T and .W fields.
    return (doc.get("T", "") + " " + doc.get("W", "")).strip()
