"""Fetch display data by post code. search() returns only codes and scores; the content needed for display is fetched here."""
from app.db import connect


def get_posts(codes: list[str]) -> dict[str, dict]:
    if not codes:
        return {}
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT external_id, url, payload->>'author', payload->>'text', payload->>'time'
               FROM raw_posts WHERE source = 'threads' AND external_id = ANY(%s)""",
            (codes,),
        )
        return {c: {"url": u, "author": a, "text": t, "time": tm} for c, u, a, t, tm in cur.fetchall()}
