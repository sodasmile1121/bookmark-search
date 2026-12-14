"""Import into raw_posts. Usage: python -m app.ingest saved.json [--source threads]

Idempotent: if (source, external_id) already exists it is skipped, so the first stored version wins.
The whole batch runs in one transaction; a failure rolls everything back.
"""
import argparse
import json
import sys

from psycopg.types.json import Jsonb

from app.adapters import threads
from app.db import connect

ADAPTERS = {threads.SOURCE: threads.to_row}  # a new source only needs one adapter registered here

INSERT_SQL = """
INSERT INTO raw_posts (source, external_id, url, payload, scraped_at)
VALUES (%(source)s, %(external_id)s, %(url)s, %(payload)s, %(scraped_at)s)
ON CONFLICT (source, external_id) DO NOTHING
"""


def insert_items(cur, to_row, items, on_invalid=None) -> list[str]:
    """Insert item by item and return statuses in the same order as items: 'new' / 'existing' (skipped) / 'invalid'.
    Incremental sync relies on this order to count consecutive existing posts."""
    statuses = []
    for item in items:
        try:
            row = to_row(item)
        except ValueError as e:
            if on_invalid:
                on_invalid(e)
            statuses.append("invalid")
            continue
        row["payload"] = Jsonb(row["payload"])
        cur.execute(INSERT_SQL, row)
        statuses.append("new" if cur.rowcount == 1 else "existing")
    return statuses


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--source", default=threads.SOURCE, choices=ADAPTERS)
    args = ap.parse_args()

    with open(args.path, encoding="utf-8") as f:
        items = json.load(f)

    to_row = ADAPTERS[args.source]
    with connect() as conn, conn.cursor() as cur:  # commits when the with-block exits, rolls back on an exception
        statuses = insert_items(cur, to_row, items, on_invalid=lambda e: print(f"Skipping invalid item: {e}", file=sys.stderr))
    inserted, skipped, invalid = (statuses.count(k) for k in ("new", "existing", "invalid"))

    print(f"{len(items)} items: {inserted} new, {skipped} already existed, {invalid} invalid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
