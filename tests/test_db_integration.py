"""Tests that run against a real PostgreSQL (with pgvector) in a throwaway database: migrations, the importer, and the indexing lock."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import psycopg

from app import db, embedding, indexing, migrate
from app.adapters import threads
from app.ingest import insert_items
from tests.dbtest import temp_database, use_database


class DatabaseTestCase(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(temp_database())
        self.url = stack
        self.enterContext(use_database(self.url))

    def query(self, sql, params=None):
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()


class MigrationTests(DatabaseTestCase):
    def test_a_fresh_database_gets_every_table(self):
        self.assertEqual(migrate.migrate(), [1])
        tables = {t for (t,) in self.query("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
        self.assertLessEqual({"raw_posts", "embedding_runs", "chunks", "embeddings", "schema_migrations"}, tables)

    def test_running_it_again_changes_nothing(self):
        migrate.migrate()
        self.assertEqual(migrate.migrate(), [])
        self.assertEqual(migrate.status(), ([1], []))

    def test_status_before_the_first_run_creates_nothing(self):
        self.assertEqual(migrate.status(), ([], [1]))
        self.assertEqual(self.query("SELECT to_regclass('schema_migrations')"), [(None,)])

    def test_a_database_made_by_hand_from_the_old_schema_is_adopted_and_keeps_its_data(self):
        sql = (migrate.MIGRATIONS_DIR / "0001_initial.sql").read_text(encoding="utf-8")
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute(sql)   # what docker used to do on the first start
            cur.execute("INSERT INTO raw_posts (source, external_id, url, payload, scraped_at) VALUES ('threads', 'KEEPME', 'u', '{}', now())")
        self.assertEqual(migrate.migrate(), [1])
        self.assertEqual(self.query("SELECT external_id FROM raw_posts"), [("KEEPME",)])

    def write_dir(self, files: dict[str, str]) -> Path:
        d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, sql in files.items():
            (d / name).write_text(sql, encoding="utf-8")
        return d

    def test_files_apply_in_version_order_and_a_new_one_is_picked_up_later(self):
        d = self.write_dir({"0002_second.sql": "INSERT INTO t VALUES (2)", "0001_first.sql": "CREATE TABLE t (n int); INSERT INTO t VALUES (1)"})
        self.assertEqual(migrate.migrate(d), [1, 2])
        self.assertEqual(self.query("SELECT n FROM t ORDER BY n"), [(1,), (2,)])
        (d / "0003_third.sql").write_text("INSERT INTO t VALUES (3)")
        self.assertEqual(migrate.migrate(d), [3])

    def test_a_failing_file_leaves_the_database_as_it_was(self):
        d = self.write_dir({"0001_ok.sql": "CREATE TABLE t (n int)", "0002_bad.sql": "SELECT * FROM table_that_does_not_exist"})
        with self.assertRaises(psycopg.errors.UndefinedTable):
            migrate.migrate(d)
        self.assertEqual(self.query("SELECT to_regclass('t'), to_regclass('schema_migrations')"), [(None, None)])

    def test_an_applied_file_that_was_edited_is_refused(self):
        d = self.write_dir({"0001_first.sql": "CREATE TABLE t (n int)"})
        migrate.migrate(d)
        (d / "0001_first.sql").write_text("CREATE TABLE t (n int, extra int)")
        with self.assertRaises(migrate.MigrationError):
            migrate.migrate(d)

    def test_badly_named_or_duplicate_versions_are_errors(self):
        with self.assertRaises(migrate.MigrationError):
            migrate.discover(self.write_dir({"first.sql": "SELECT 1"}))
        with self.assertRaises(migrate.MigrationError):
            migrate.discover(self.write_dir({"0001_a.sql": "SELECT 1", "0001_b.sql": "SELECT 1"}))


class PostsTestCase(DatabaseTestCase):
    def setUp(self):
        super().setUp()
        migrate.migrate()

    def add_posts(self, *codes, text="內文"):
        items = [{"code": c, "url": f"https://www.threads.com/@a/post/{c}", "scrapedAt": "2026-12-10T08:30:00Z", "text": text} for c in codes]
        with db.connect() as conn, conn.cursor() as cur:
            return insert_items(cur, threads.to_row, items)


class IngestTests(PostsTestCase):
    def test_importing_twice_adds_nothing_and_the_first_version_wins(self):
        self.assertEqual(self.add_posts("AAAAA", "BBBBB", text="first"), ["new", "new"])
        self.assertEqual(self.add_posts("AAAAA", "CCCCC", text="edited"), ["existing", "new"])
        rows = dict(self.query("SELECT external_id, payload->>'text' FROM raw_posts"))
        self.assertEqual(rows, {"AAAAA": "first", "BBBBB": "first", "CCCCC": "edited"})


class IndexingTests(PostsTestCase):
    """The embedding model is replaced by a stub: these tests are about the database, not about vectors."""

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(embedding, "MODEL_NAME", "stub-model"))
        self.gate, self.started = threading.Event(), threading.Event()
        self.block = False

        def fake_embed(texts, batch_size=16):
            if self.block:
                self.started.set()
                self.gate.wait(timeout=10)
            return [[0.001 * (i + 1)] * embedding.DIM for i, _ in enumerate(texts)]
        self.enterContext(patch.object(embedding, "embed", fake_embed))
        self.run_id = self.query("INSERT INTO embedding_runs (model, chunk_strategy) VALUES ('stub-model', 'text_v1') RETURNING id")[0][0]

    def count_vectors(self):
        return self.query("SELECT count(*) FROM embeddings WHERE run_id = %s", (self.run_id,))[0][0]

    def test_only_posts_without_a_vector_are_embedded(self):
        self.add_posts("AAAAA", "BBBBB", "CCCCC")
        self.assertEqual(indexing.index_new_posts(self.run_id), 3)
        self.assertEqual(indexing.index_new_posts(self.run_id), 0)
        self.add_posts("DDDDD")
        self.assertEqual(indexing.index_new_posts(self.run_id), 1)
        self.assertEqual(self.count_vectors(), 4)

    def test_a_second_job_while_one_is_running_is_turned_away_not_crashed(self):
        self.add_posts("AAAAA", "BBBBB", "CCCCC")
        self.block, result = True, {}
        first = threading.Thread(target=lambda: result.update(n=indexing.index_new_posts(self.run_id)))
        first.start()
        self.assertTrue(self.started.wait(timeout=10), "the first job never reached the embedding step")
        with self.assertRaises(indexing.IndexingBusy):
            indexing.index_new_posts(self.run_id)
        self.gate.set()
        first.join(timeout=10)
        self.assertEqual(result["n"], 3)
        self.block = False
        self.assertEqual(indexing.index_new_posts(self.run_id), 0)    # the lock is gone once the first job committed
        self.assertEqual(self.count_vectors(), 3)                     # three vectors, not six and not an error

    def test_a_job_that_fails_releases_the_lock_and_adds_nothing(self):
        self.add_posts("AAAAA", "BBBBB")
        with patch.object(embedding, "embed", side_effect=RuntimeError("model crashed")):
            with self.assertRaises(RuntimeError):
                indexing.index_new_posts(self.run_id)
        self.assertEqual(self.count_vectors(), 0)
        self.assertEqual(indexing.index_new_posts(self.run_id), 2)

    def test_building_a_new_run_is_also_one_at_a_time(self):
        self.add_posts("AAAAA")
        with psycopg.connect(self.url, autocommit=True) as other:
            other.execute("SELECT pg_advisory_lock(%s::int, 0::int)", (indexing._LOCK_REBUILD,))
            with self.assertRaises(indexing.IndexingBusy):
                indexing.build_run("text_v1")
        self.assertIsInstance(indexing.build_run("text_v1"), int)

    def test_the_wrong_model_is_refused(self):
        other = self.query("INSERT INTO embedding_runs (model, chunk_strategy) VALUES ('another-model', 'text_v1') RETURNING id")[0][0]
        with self.assertRaises(RuntimeError):
            indexing.index_new_posts(other)


if __name__ == "__main__":
    unittest.main()
