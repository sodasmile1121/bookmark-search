"""Keyword (BM25) search over the same chunks the vector search uses.

The index lives in process memory. It is a snapshot of one run's chunks, so it is rebuilt whenever the
run's contents change (checked with a cheap version query on every search). Rebuilding a few hundred
posts takes about 10 ms. With several worker processes each one keeps its own copy and notices changes
on its own; at a much larger scale a database-side index would be the better fit.
"""
import math
import re
import threading
from collections import Counter, defaultdict

from app.db import connect

# A post only gets a keyword score if it contains at least this fraction of the query's distinct terms.
# BM25 alone happily ranks posts that share one generic term ("優惠", "推薦") with a topical query; those
# votes then crowd out good vector results. Requiring most terms to match keeps BM25 for queries whose
# words really appear in the post (proper nouns, exact phrases) and silent when they do not.
MIN_COVERAGE = 0.5

_ASCII_WORD = re.compile(r"[a-z0-9]+")
_CJK_RUN = re.compile(r"[぀-ヿ一-鿿]+")  # kana + CJK ideographs


def tokenize(text: str) -> list[str]:
    """Lowercased ASCII words, plus overlapping character bigrams for runs of CJK text.

    Chinese has no spaces and a dictionary-based segmenter mis-splits proper nouns and Taiwanese slang,
    so we use character bigrams: no dictionary, context-independent, and the query and the documents
    are always tokenized identically. A run of a single character is kept as a unigram.
    Query and documents must always go through this same function.
    """
    text = text.lower()
    tokens = _ASCII_WORD.findall(text)
    for run in _CJK_RUN.findall(text):
        tokens += [run[i:i + 2] for i in range(len(run) - 1)] or [run]
    return tokens


class BM25Index:
    """Okapi BM25 with Lucene-style IDF (never negative). Immutable once built."""

    def __init__(self, codes: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.codes = codes
        self.k1, self.b = k1, b
        self._doc_len: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)  # term -> [(doc, term freq)]
        for doc, text in enumerate(texts):
            tokens = tokenize(text)
            self._doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self._postings[term].append((doc, tf))
        self._avgdl = (sum(self._doc_len) / len(codes)) if codes else 0.0

    def __len__(self) -> int:
        return len(self.codes)

    def search(self, query: str, k: int, min_coverage: float = 0.0) -> list[tuple[str, float]]:
        """Top-k (post code, BM25 score).

        Documents sharing no term with the query are not returned. With min_coverage > 0, documents that
        match fewer than that fraction of the query's distinct terms are dropped as well.
        """
        n, avgdl = len(self.codes), self._avgdl or 1.0
        query_terms = set(tokenize(query))
        scores: dict[int, float] = defaultdict(float)
        matched: dict[int, int] = defaultdict(int)  # how many distinct query terms each document contains
        for term in query_terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))  # rarer term -> larger weight
            for doc, tf in postings:
                norm = 1 - self.b + self.b * self._doc_len[doc] / avgdl  # longer document -> discounted
                scores[doc] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
                matched[doc] += 1
        if min_coverage > 0:
            scores = {doc: s for doc, s in scores.items() if matched[doc] / len(query_terms) >= min_coverage}
        top = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [(self.codes[doc], score) for doc, score in top]


# ---- per-run cache, refreshed when the run's contents change ----

_cache: dict[int, tuple[tuple[int, int], BM25Index]] = {}
_lock = threading.Lock()

_VERSION_SQL = "SELECT count(*), coalesce(max(chunk_id), 0) FROM embeddings WHERE run_id = %s"
_DOCS_SQL = """
SELECT r.external_id, c.text, c.id
FROM embeddings e
JOIN chunks c    ON c.id = e.chunk_id
JOIN raw_posts r ON r.id = c.post_id
WHERE e.run_id = %s
ORDER BY c.id
"""


def get_index(run_id: int) -> BM25Index:
    """Return the BM25 index for a run, rebuilding it if posts were added since it was built.

    The "version" is (number of chunks in the run, largest chunk id). Adding a post always changes both.
    Raw posts are never edited in place, so chunk text does not change for an existing chunk.
    """
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT 1 FROM embedding_runs WHERE id = %s", (run_id,))
        if cur.fetchone() is None:
            raise ValueError(f"Run {run_id} not found")
        cur.execute(_VERSION_SQL, (run_id,))
        version = cur.fetchone()
        cached = _cache.get(run_id)
        if cached and cached[0] == version:
            return cached[1]
        with _lock:  # several request threads may notice the change at once; build only once
            cached = _cache.get(run_id)
            if cached and cached[0] == version:
                return cached[1]
            cur.execute(_DOCS_SQL, (run_id,))
            rows = cur.fetchall()
            index = BM25Index([r[0] for r in rows], [r[1] for r in rows])
            # store the version of the rows we actually loaded, not the one read earlier
            _cache[run_id] = ((len(rows), max((r[2] for r in rows), default=0)), index)
            return index


def keyword_search(query: str, k: int, run_id: int) -> list[tuple[str, float]]:
    """BM25 search. Same signature and return shape as search.search, so the two are interchangeable."""
    return get_index(run_id).search(query, k, MIN_COVERAGE)
