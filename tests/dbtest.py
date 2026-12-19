"""A throwaway PostgreSQL database for the tests that need a real one.

It connects to the server named by TEST_DATABASE_URL (or DATABASE_URL), creates a database called rag_test_<random>, hands
its URL to the test and drops it afterwards. The configured database itself (your posts) is never opened for writing.
When no server is reachable the tests are skipped, not failed, so `python -m unittest discover tests` works anywhere.
"""
import contextlib
import os
import secrets
import unittest

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app import db


@contextlib.contextmanager
def temp_database():
    url = os.environ.get("TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not url:
        raise unittest.SkipTest("no DATABASE_URL: skipping the tests that need PostgreSQL")
    name = "rag_test_" + secrets.token_hex(6)
    try:
        admin = psycopg.connect(make_conninfo(url, dbname="postgres"), autocommit=True, connect_timeout=3)
    except psycopg.Error as e:
        raise unittest.SkipTest(f"cannot reach PostgreSQL: {e}")
    try:
        try:
            admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        except psycopg.Error as e:
            raise unittest.SkipTest(f"cannot create a test database: {e}")
        try:
            yield make_conninfo(url, dbname=name)
        finally:
            db.close_pool()
            admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
    finally:
        admin.close()


@contextlib.contextmanager
def use_database(url: str):
    """Point app.db at `url` for the duration of the block (the pool is rebuilt on both sides)."""
    old = os.environ.get("DATABASE_URL")
    db.close_pool()
    os.environ["DATABASE_URL"] = url
    try:
        yield
    finally:
        db.close_pool()
        if old is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = old
