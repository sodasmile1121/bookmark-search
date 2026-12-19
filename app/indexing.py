"""Build and incrementally update the vector index.

  python -m app.indexing                 embed posts that have no vector yet into the run in SEARCH_RUN_ID (daily use, new posts only)
  python -m app.indexing --rebuild       create a brand-new run with the given strategy (when changing the model or chunking)

Both modes run in a single transaction: a failure rolls everything back, never leaving a half-embedded run.

Two runs of the same job must not overlap: they would both try to add the same vectors and the second would fail on the
primary key and roll back its whole batch. Each job therefore takes a PostgreSQL advisory lock first; if another one holds
it, IndexingBusy is raised right away (nothing waits, nothing is half done). The lock belongs to the transaction, so it is
released when the job commits, fails, or its connection dies.
"""
import argparse
import json
import os

from app import embedding
from app.db import connect
from app.processing.clean import clean_box_text

# Chunking strategies: payload -> the text to embed. Adding a strategy is one line here.
STRATEGIES = {
    "text_v1": lambda p: p["text"],
    "box_text_clean_v1": lambda p: clean_box_text(p["boxText"]),
}
DEFAULT_STRATEGY = "text_v1"

_LOCK_ADD = 7001      # advisory-lock namespace for adding to a run (the second number is the run id)
_LOCK_REBUILD = 7002  # namespace for building a brand-new run


class IndexingBusy(RuntimeError):
    """Another job is already doing this indexing work."""


def _take_lock(cur, namespace: int, key: int) -> None:
    cur.execute("SELECT pg_try_advisory_xact_lock(%s::int, %s::int)", (namespace, key))
    if not cur.fetchone()[0]:
        raise IndexingBusy("indexing is already running")


def _vec(v: list[float]) -> str:
    return "[" + ",".join(map(str, v)) + "]"


def index_new_posts(run_id: int, batch_size: int = 16) -> int:
    """Embed only the posts that have no vector in this run and add them; existing vectors are left untouched. Returns the number of posts added.

    The same model on the same text yields almost identical vectors, so there is no need to recompute old ones;
    but vectors from different models cannot be compared, so a run whose model differs from the current setting is rejected.
    """
    with connect() as conn, conn.cursor() as cur:
        _take_lock(cur, _LOCK_ADD, run_id)
        cur.execute("SELECT model, chunk_strategy FROM embedding_runs WHERE id = %s", (run_id,))
        row = cur.fetchone()
        if row is None:
            raise ValueError(f"Run {run_id} not found")
        model, strategy = row
        if model != embedding.MODEL_NAME:
            raise RuntimeError(f"Run {run_id} uses {model}, but the current setting is {embedding.MODEL_NAME}; vectors from different models cannot share a run. Use --rebuild instead")
        make_text = STRATEGIES[strategy]

        cur.execute(
            """SELECT r.id, r.payload FROM raw_posts r
               WHERE r.source = 'threads'
                 AND NOT EXISTS (SELECT 1 FROM chunks c JOIN embeddings e ON e.chunk_id = c.id
                                 WHERE c.post_id = r.id AND e.run_id = %s)
               ORDER BY r.id""",
            (run_id,),
        )
        new_posts = cur.fetchall()
        if not new_posts:
            return 0

        texts = [make_text(payload) for _, payload in new_posts]
        vectors = embedding.embed(texts, batch_size=batch_size)
        for (post_id, _), text, v in zip(new_posts, texts, vectors):
            cur.execute(
                """INSERT INTO chunks (post_id, strategy, chunk_index, text) VALUES (%s, %s, 0, %s)
                   ON CONFLICT (post_id, strategy, chunk_index) DO UPDATE SET text = EXCLUDED.text
                   RETURNING id""",
                (post_id, strategy, text),
            )
            chunk_id = cur.fetchone()[0]
            cur.execute("INSERT INTO embeddings (chunk_id, run_id, vector) VALUES (%s, %s, %s::vector) ON CONFLICT (chunk_id, run_id) DO NOTHING",
                        (chunk_id, run_id, _vec(v)))
    return len(new_posts)


def build_run(strategy: str, batch_size: int = 16) -> int:
    """Create a brand-new run and re-embed every post (only needed when changing the model or strategy)."""
    make_text = STRATEGIES[strategy]
    with connect() as conn, conn.cursor() as cur:
        _take_lock(cur, _LOCK_REBUILD, 0)
        cur.execute("SELECT id, payload FROM raw_posts WHERE source = 'threads' ORDER BY id")
        posts = cur.fetchall()
        texts = [make_text(payload) for _, payload in posts]
        vectors = embedding.embed(texts, batch_size=batch_size)

        cur.execute(
            "INSERT INTO embedding_runs (model, chunk_strategy, params) VALUES (%s, %s, %s) RETURNING id",
            (embedding.MODEL_NAME, strategy, json.dumps({"normalized": True, "batch_size": batch_size})),
        )
        run_id = cur.fetchone()[0]
        for (post_id, _), text, v in zip(posts, texts, vectors):
            cur.execute(
                """INSERT INTO chunks (post_id, strategy, chunk_index, text) VALUES (%s, %s, 0, %s)
                   ON CONFLICT (post_id, strategy, chunk_index) DO UPDATE SET text = EXCLUDED.text
                   RETURNING id""",
                (post_id, strategy, text),
            )
            cur.execute("INSERT INTO embeddings (chunk_id, run_id, vector) VALUES (%s, %s, %s::vector) ON CONFLICT (chunk_id, run_id) DO NOTHING",
                        (cur.fetchone()[0], run_id, _vec(v)))
    return run_id


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="create a brand-new run (recompute everything)")
    ap.add_argument("--strategy", default=DEFAULT_STRATEGY, choices=STRATEGIES, help="chunking strategy used with --rebuild")
    args = ap.parse_args()
    if args.rebuild:
        print(f"Done, new run_id = {build_run(args.strategy)}")
    else:
        run_id = int(os.environ["SEARCH_RUN_ID"])
        print(f"run {run_id}: added {index_new_posts(run_id)} posts")
