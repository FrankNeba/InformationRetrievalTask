"""Boolean (AND, OR, NOT) and positional phrase query engine.

Uses explicit two-pointer sorted postings merges (intersect, union, and_not)
and positional verification for quoted phrases, with standard operator
precedence: NOT > AND > OR, plus parentheses.
"""

import re
from textproc import process


class BooleanQueryError(ValueError):
    """Raised when a Boolean or phrase query has invalid syntax."""


def intersect(p1, p2):
    """Sorted-list postings intersection (AND)."""
    res = []
    i = j = 0
    while i < len(p1) and j < len(p2):
        if p1[i] == p2[j]:
            res.append(p1[i])
            i += 1
            j += 1
        elif p1[i] < p2[j]:
            i += 1
        else:
            j += 1
    return res


def union(p1, p2):
    """Sorted-list postings union (OR)."""
    res = []
    i = j = 0
    while i < len(p1) and j < len(p2):
        if p1[i] == p2[j]:
            res.append(p1[i])
            i += 1
            j += 1
        elif p1[i] < p2[j]:
            res.append(p1[i])
            i += 1
        else:
            res.append(p2[j])
            j += 1
    if i < len(p1):
        res.extend(p1[i:])
    if j < len(p2):
        res.extend(p2[j:])
    return res


def and_not(p1, p2):
    """Sorted-list postings difference (p1 AND NOT p2)."""
    res = []
    i = j = 0
    while i < len(p1) and j < len(p2):
        if p1[i] == p2[j]:
            i += 1
            j += 1
        elif p1[i] < p2[j]:
            res.append(p1[i])
            i += 1
        else:
            j += 1
    if i < len(p1):
        res.extend(p1[i:])
    return res


def intersect_many(lists):
    """Intersect multiple postings lists, ordered by increasing df."""
    if not lists:
        return []
    # Query optimisation (Lecture 2): start with shortest postings list to shrink
    # intermediate results as early as possible.
    ordered = sorted(lists, key=len)
    result = ordered[0]
    for lst in ordered[1:]:
        if not result:
            return []
        result = intersect(result, lst)
    return result


def phrase_search(phrase, index):
    """Return sorted doc_ids where the phrase terms occur consecutively."""
    terms = process(phrase, stop=index.stop, stem=index.stem)
    if not terms:
        return []
    doc_lists = [index.doc_list(t) for t in terms]
    candidates = intersect_many(doc_lists)
    if len(terms) == 1 or not candidates:
        return candidates

    matches = []
    for doc_id in candidates:
        # Convert subsequent term positions to sets for O(1) offset lookup.
        pos_sets = [set(index.postings[t][doc_id]) for t in terms[1:]]
        first_positions = index.postings[terms[0]][doc_id]
        for p in first_positions:
            # All terms must appear at consecutive positions p, p+1, p+2, ...
            if all((p + offset) in pos_sets[offset - 1] for offset in range(1, len(terms))):
                matches.append(doc_id)
                break
    return matches


def _term_search(term_text, index):
    """Search a single unquoted term (may produce 0 or 1+ tokens)."""
    terms = process(term_text, stop=index.stop, stem=index.stem)
    if not terms:
        return []
    return intersect_many([index.doc_list(t) for t in terms])


_TOKEN_SPEC = re.compile(r'"([^"]*)"|(\()|(\))|([^\s()"]+)')


def _tokenize_query(query_str):
    """Tokenise a Boolean query into (kind, value) pairs."""
    if query_str.count('"') % 2 != 0:
        raise BooleanQueryError("Unclosed quotation mark in query.")
    tokens = []
    for m in _TOKEN_SPEC.finditer(query_str):
        phrase, lparen, rparen, word = m.groups()
        if phrase is not None:
            tokens.append(("PHRASE", phrase))
        elif lparen is not None:
            tokens.append(("LPAREN", "("))
        elif rparen is not None:
            tokens.append(("RPAREN", ")"))
        else:
            upper = word.upper()
            if upper in ("AND", "OR", "NOT"):
                tokens.append((upper, upper))
            else:
                tokens.append(("TERM", word))
    return tokens


class _Parser:
    """Recursive-descent Boolean query parser (NOT > AND > OR)."""

    def __init__(self, tokens, index):
        self.tokens = tokens
        self.pos = 0
        self.index = index

    def _peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self):
        if not self.tokens:
            raise BooleanQueryError("Query is empty.")
        result = self._parse_or()
        if self._peek() is not None:
            kind, val = self._peek()
            raise BooleanQueryError(f"Unexpected token '{val}' in query.")
        return result

    def _parse_or(self):
        left = self._parse_and()
        while self._peek() and self._peek()[0] == "OR":
            self._consume()
            right = self._parse_and()
            left = union(left, right)
        return left

    def _parse_and(self):
        left = self._parse_not()
        while self._peek():
            kind = self._peek()[0]
            if kind == "AND":
                self._consume()
                if self._peek() and self._peek()[0] == "NOT":
                    # Use sorted-merge difference (and_not) instead of full complement.
                    self._consume()
                    right = self._parse_atom()
                    left = and_not(left, right)
                else:
                    right = self._parse_not()
                    left = intersect(left, right)
            elif kind in ("TERM", "PHRASE", "LPAREN", "NOT"):
                # Implicit AND between adjacent terms/phrases
                right = self._parse_not()
                left = intersect(left, right)
            else:
                break
        return left

    def _parse_not(self):
        if self._peek() and self._peek()[0] == "NOT":
            self._consume()
            operand = self._parse_not()
            return and_not(self.index.doc_ids, operand)
        return self._parse_atom()

    def _parse_atom(self):
        tok = self._peek()
        if tok is None:
            raise BooleanQueryError("Unexpected end of query.")
        kind, val = tok
        if kind == "LPAREN":
            self._consume()
            res = self._parse_or()
            if not self._peek() or self._peek()[0] != "RPAREN":
                raise BooleanQueryError("Missing closing parenthesis ')'.")
            self._consume()
            return res
        if kind == "PHRASE":
            self._consume()
            return phrase_search(val, self.index)
        if kind == "TERM":
            self._consume()
            return _term_search(val, self.index)
        raise BooleanQueryError(f"Unexpected operator '{val}' where a term was expected.")


def evaluate_boolean(query_str, index):
    """Evaluate a Boolean/phrase query string and return sorted matching doc_ids."""
    tokens = _tokenize_query(query_str.strip())
    return _Parser(tokens, index).parse()
