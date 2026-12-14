import os

import psycopg


def connect() -> psycopg.Connection:
    # configuration always comes from environment variables, never hard-coded
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set (see .env.example)")
    return psycopg.connect(url)
