"""Vector search: take a query and return the k closest posts. Retrieval only, nothing about display."""
from app import embedding
from app.db import connect


_CHECK_MODEL = """
SELECT model
FROM embedding_runs
WHERE id = %(run)s
"""

_SQL = """
SELECT r.external_id, 1 - (e.vector <=> %(q)s::vector) AS score
FROM embeddings e
JOIN chunks c      ON c.id = e.chunk_id
JOIN raw_posts r   ON r.id = c.post_id
WHERE e.run_id = %(run)s
ORDER BY e.vector <=> %(q)s::vector
LIMIT %(k)s
"""


_run_models: dict[int, str] = {}   # run id -> the model that produced its vectors; a run is never edited after it is created


def _check_run_model(cur, run_id: int) -> None:
    """Make sure the query would be embedded by the same model as the run's vectors. The database lookup happens once per
    run and process; a run that does not exist is not cached, so it is found as soon as it is created."""
    run_model = _run_models.get(run_id)
    if run_model is None:
        cur.execute(_CHECK_MODEL, {"run": run_id})
        row = cur.fetchone()
        if row is None:
            raise ValueError(f"Run {run_id} not found")
        run_model = _run_models[run_id] = row[0]
    if run_model != embedding.MODEL_NAME:
        raise RuntimeError(
            f"Run {run_id} was embedded with {run_model}, but the query would use {embedding.MODEL_NAME}; "
            "vectors from different models cannot be compared"
        )


def search(query: str, k: int, run_id: int) -> list[tuple[str, float]]:
    """Return [(post code external_id, cosine similarity), ...], most similar first.

    The query vector must come from the same model as the run's vectors; otherwise the two live in
    different vector spaces and distances are meaningless.
    With equal dimensions the database raises no error and silently returns poor results, so the model is checked before searching.
    Each post currently has a single chunk, so there are no duplicates; with multi-chunk posts, deduplicate by post here.
    """
    with connect() as conn, conn.cursor() as cur:
        _check_run_model(cur, run_id)
        q = "[" + ",".join(map(str, embedding.embed([query])[0])) + "]"  # only spend time embedding once the check passes
        cur.execute(_SQL, {"q": q, "run": run_id, "k": k})
        return [(code, float(score)) for code, score in cur.fetchall()]
