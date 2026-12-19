"""Keyword (BM25) search over the same chunks the vector search uses.

The index lives in process memory. It is a snapshot of one run's chunks, so it is rebuilt whenever the
run's contents change (checked with a cheap version query on every search). Rebuilding a few hundred
posts takes about 10 ms. With several worker processes each one keeps its own copy and notices changes
on its own; at a much larger scale a database-side index would be the better fit.

The scoring itself (tokenizing, BM25, the coverage gate) is in app/bm25.py and needs no database.
"""
import threading

from app.bm25 import MIN_COVERAGE, BM25Index, tokenize  # noqa: F401  (re-exported for callers that import them from here)
from app.db import connect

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
