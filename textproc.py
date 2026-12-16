"""Text processing pipeline: tokenisation, stop-word removal, Porter stemming.

Uses NLTK's PorterStemmer when available, with a standard pure-Python Porter
(1980) stemmer fallback so the pipeline runs with zero external dependencies.
"""

import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
TOKEN_RE = re.compile(r"[a-z0-9]+")


def load_stopwords(path=DATA_DIR / "english_stopwords.txt"):
    """Load the 198 English stop words from english_stopwords.txt."""
    return set(Path(path).read_text(encoding="utf-8").split())


class _PurePorterStemmer:
    """Standard Porter (1980) stemming algorithm in pure Python."""

    _VOWELS = set("aeiou")

    def _cons(self, word, i):
        ch = word[i]
        if ch in self._VOWELS:
            return False
        if ch == "y":
            return True if i == 0 else not self._cons(word, i - 1)
        return True

    def _m(self, word):
        """Measure m: number of VC sequences in word."""
        n = len(word)
        i = 0
        # Skip leading consonants
        while i < n and self._cons(word, i):
            i += 1
        m = 0
        while i < n:
            while i < n and not self._cons(word, i):
                i += 1
            if i >= n:
                break
            while i < n and self._cons(word, i):
                i += 1
            m += 1
        return m

    def _has_vowel(self, word):
        return any(not self._cons(word, i) for i in range(len(word)))

    def _double_c(self, word):
        return len(word) >= 2 and word[-1] == word[-2] and self._cons(word, len(word) - 1)

    def _cvc(self, word):
        if len(word) < 3:
            return False
        return (
            self._cons(word, len(word) - 1)
            and not self._cons(word, len(word) - 2)
            and self._cons(word, len(word) - 3)
            and word[-1] not in ("w", "x", "y")
        )

    def _step1ab(self, w):
        if w.endswith("sses"):
            w = w[:-2]
        elif w.endswith("ies"):
            w = w[:-2]
        elif not w.endswith("ss") and w.endswith("s"):
            w = w[:-1]

        flag = False
        if w.endswith("eed"):
            stem = w[:-3]
            if self._m(stem) > 0:
                w = w[:-1]
        elif w.endswith("ed"):
            stem = w[:-2]
            if self._has_vowel(stem):
                w = stem
                flag = True
        elif w.endswith("ing"):
            stem = w[:-3]
            if self._has_vowel(stem):
                w = stem
                flag = True

        if flag:
            if w.endswith(("at", "bl", "iz")):
                w += "e"
            elif self._double_c(w) and w[-1] not in ("l", "s", "z"):
                w = w[:-1]
            elif self._m(w) == 1 and self._cvc(w):
                w += "e"
        return w

    def _step1c(self, w):
        if w.endswith("y") and len(w) > 1 and self._has_vowel(w[:-1]):
            w = w[:-1] + "i"
        return w

    def _step2(self, w):
        rules = (
            ("ational", "ate"), ("tional", "tion"), ("enci", "ence"),
            ("anci", "ance"), ("izer", "ize"), ("bli", "ble"),
            ("alli", "al"), ("entli", "ent"), ("eli", "e"),
            ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
            ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
            ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"),
            ("iviti", "ive"), ("biliti", "ble"), ("logi", "log"),
        )
        for suf, rep in rules:
            if w.endswith(suf):
                stem = w[:-len(suf)]
                if self._m(stem) > 0:
                    return stem + rep
                return w
        return w

    def _step3(self, w):
        rules = (
            ("icate", "ic"), ("ative", ""), ("alize", "al"),
            ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", ""),
        )
        for suf, rep in rules:
            if w.endswith(suf):
                stem = w[:-len(suf)]
                if self._m(stem) > 0:
                    return stem + rep
                return w
        return w

    def _step4(self, w):
        suffixes = (
            "al", "ance", "ence", "er", "ic", "able", "ible", "ant",
            "ement", "ment", "ent", "ion", "ou", "ism", "ate", "iti",
            "ous", "ive", "ize",
        )
        for suf in suffixes:
            if w.endswith(suf):
                stem = w[:-len(suf)]
                if suf == "ion":
                    if self._m(stem) > 1 and stem and stem[-1] in ("s", "t"):
                        return stem
                elif self._m(stem) > 1:
                    return stem
                return w
        return w

    def _step5(self, w):
        if w.endswith("e"):
            stem = w[:-1]
            m = self._m(stem)
            if m > 1 or (m == 1 and not self._cvc(stem)):
                w = stem
        if w.endswith("ll") and self._m(w[:-1]) > 1:
            w = w[:-1]
        return w

    def stem(self, word):
        if len(word) <= 2:
            return word
        w = self._step1ab(word)
        w = self._step1c(w)
        w = self._step2(w)
        w = self._step3(w)
        w = self._step4(w)
        w = self._step5(w)
        return w


def _make_stemmer():
    # Prefer NLTK's PorterStemmer if installed; fall back to pure-Python Porter 1980.
    try:
        from nltk.stem import PorterStemmer
        return PorterStemmer()
    except ImportError:
        return _PurePorterStemmer()


_STEMMER = _make_stemmer()
# Memoise stems so repeated words across 1,400 abstracts are stemmed only once.
_STEM_CACHE = {}
_STOPWORDS = load_stopwords()


def stem_word(word):
    """Stem a single lower-cased token using a memoised Porter stemmer."""
    res = _STEM_CACHE.get(word)
    if res is None:
        res = _STEMMER.stem(word)
        _STEM_CACHE[word] = res
    return res


def tokenize(text):
    """Lower-case and split text into alphanumeric tokens."""
    return TOKEN_RE.findall(text.lower())


def process(text, stop=True, stem=True, stopwords=None):
    """Run the full text-processing pipeline on a string.

    Args:
        text: Input string (document or query).
        stop: If True, remove English stop words.
        stem: If True, apply Porter stemming.
        stopwords: Optional custom stop-word set; defaults to english_stopwords.txt.
    """
    tokens = tokenize(text)
    if stop:
        sw = _STOPWORDS if stopwords is None else stopwords
        tokens = [t for t in tokens if t not in sw]
    if stem:
        # Stem after stop-word removal so stop words are matched in their raw form.
        tokens = [stem_word(t) for t in tokens]
    return tokens
