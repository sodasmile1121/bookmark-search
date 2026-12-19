"""Database access: a small connection pool shared by the whole process.

Opening a PostgreSQL connection costs more than a query on a few hundred rows, and one search used to open two (the
search itself and then the post lookup). The pool keeps a few connections open and hands them out.

Use it exactly like a plain connection:

    with connect() as conn, conn.cursor() as cur:
        ...

Leaving the block commits (or rolls back after an exception) and returns the connection to the pool; it is not closed.
"""
import atexit
import os
import threading

from psycopg_pool import ConnectionPool

_pool: ConnectionPool | None = None
_lock = threading.Lock()


def _make_pool(url: str) -> ConnectionPool:
    pool = ConnectionPool(
        url,
        min_size=1,
        max_size=int(os.environ.get("DB_POOL_MAX", "4")),
        check=ConnectionPool.check_connection,   # a connection the server dropped (restart, idle timeout) is replaced, not handed out
        open=True,
        name="app",
    )
    pool.wait(timeout=10)                          # fail fast with a clear error if the database is unreachable
    return pool


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        with _lock:
            if _pool is None:
                # configuration always comes from environment variables, never hard-coded
                url = os.environ.get("DATABASE_URL")
                if not url:
                    raise RuntimeError("DATABASE_URL is not set. Load the settings first: set -a; . ./.env; set +a   (see .env.example)")
                _pool = _make_pool(url)
    return _pool


def connect():
    """A context manager that yields a pooled connection (see the module docstring)."""
    return get_pool().connection()


def close_pool() -> None:
    """Close the pool. Tests call it to point the process at another database; the next connect() opens a new one."""
    global _pool
    with _lock:
        if _pool is not None:
            _pool.close()
            _pool = None


atexit.register(close_pool)
