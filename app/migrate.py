"""Apply the SQL files in migrations/ to the database, in order, each exactly once.

  python -m app.migrate            apply what is missing
  python -m app.migrate --status   show what is applied and what is pending, change nothing

Files are named NNNN_description.sql (0001_initial.sql, 0002_add_tags.sql, ...). A file that has been applied is recorded in
the schema_migrations table together with a checksum, so:
  - running it again does nothing;
  - editing a file that was already applied is refused (write a new migration instead);
  - one run applies all pending files in a single transaction, so a failing file leaves the database as it was.
A database that was created by hand from the old schema.sql needs nothing special: 0001 only uses IF NOT EXISTS, so it
runs as a no-op there and is then recorded.
"""
import argparse
import hashlib
import re
from pathlib import Path

from app.db import connect

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"
_NAME = re.compile(r"(\d{4})_[a-z0-9_]+\.sql")
_LOCK = (7003, 1)   # advisory lock so two processes never migrate at the same time (the second waits, then finds nothing to do)

_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     INT         PRIMARY KEY,
    name        TEXT        NOT NULL,
    checksum    TEXT        NOT NULL,
    applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


class MigrationError(RuntimeError):
    pass


def discover(directory: Path = MIGRATIONS_DIR) -> list[tuple[int, str, str, str]]:
    """[(version, file name, sql, checksum)] in version order. Odd file names and duplicate versions are errors, not skipped."""
    found = []
    for path in sorted(Path(directory).glob("*.sql")):
        m = _NAME.fullmatch(path.name)
        if not m:
            raise MigrationError(f"{path.name}: migration files must be named NNNN_description.sql")
        sql = path.read_text(encoding="utf-8")
        found.append((int(m.group(1)), path.name, sql, hashlib.sha256(sql.encode("utf-8")).hexdigest()))
    versions = [v for v, *_ in found]
    if len(set(versions)) != len(versions):
        raise MigrationError("two migration files share a version number")
    return found


def status(directory: Path = MIGRATIONS_DIR) -> tuple[list[int], list[int]]:
    """(applied versions, pending versions). Read-only: creates nothing."""
    files = discover(directory)
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT to_regclass('schema_migrations') IS NOT NULL")
        applied = set()
        if cur.fetchone()[0]:
            cur.execute("SELECT version FROM schema_migrations")
            applied = {v for (v,) in cur.fetchall()}
    return sorted(applied), [v for v, *_ in files if v not in applied]


def migrate(directory: Path = MIGRATIONS_DIR) -> list[int]:
    """Apply every pending file. Returns the versions applied by this call."""
    files = discover(directory)
    applied_now = []
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(%s::int, %s::int)", _LOCK)
        cur.execute(_TABLE)
        cur.execute("SELECT version, checksum FROM schema_migrations")
        done = dict(cur.fetchall())
        for version, name, sql, checksum in files:
            if version in done:
                if done[version] != checksum:
                    raise MigrationError(f"{name} was edited after it was applied; leave it alone and add a new migration")
                continue
            cur.execute(sql)
            cur.execute("INSERT INTO schema_migrations (version, name, checksum) VALUES (%s, %s, %s)", (version, name, checksum))
            applied_now.append(version)
    return applied_now


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true", help="only show what is applied and what is pending")
    args = ap.parse_args()
    if args.status:
        applied, pending = status()
        print(f"applied: {applied or 'none'}   pending: {pending or 'none'}")
    else:
        done = migrate()
        print(f"applied {done}" if done else "nothing to apply, the database is up to date")
