"""insert_items is the importer shared by the CLI and the API; the extension counts consecutive 'existing' results from its order."""
import unittest

from psycopg.types.json import Jsonb

from app.adapters import threads
from app.ingest import insert_items
from tests.fakes import FakeCursor


def item(code, **changes):
    d = {"code": code, "url": f"https://www.threads.com/@a/post/{code}", "scrapedAt": "2026-12-10T08:30:00Z", "text": "t"}
    d.update(changes)
    return d


class InsertItemsTests(unittest.TestCase):
    def test_statuses_follow_the_input_order(self):
        cur = FakeCursor(existing=[("threads", "BBBBB")])
        items = [item("AAAAA"), item("BBBBB"), {"code": "CCCCC"}, item("DDDDD")]
        self.assertEqual(insert_items(cur, threads.to_row, items), ["new", "existing", "invalid", "new"])

    def test_an_invalid_item_is_reported_and_never_reaches_the_database(self):
        cur, seen = FakeCursor(), []
        insert_items(cur, threads.to_row, [{"code": "x"}, item("AAAAA")], on_invalid=seen.append)
        self.assertEqual(len(seen), 1)
        self.assertIsInstance(seen[0], ValueError)
        self.assertEqual([r["external_id"] for r in cur.rows], ["AAAAA"])

    def test_the_payload_is_wrapped_for_jsonb_and_keeps_the_whole_item(self):
        cur = FakeCursor()
        insert_items(cur, threads.to_row, [item("AAAAA", extra=1)])
        self.assertIsInstance(cur.rows[0]["payload"], Jsonb)
        self.assertEqual(cur.rows[0]["payload"].obj["extra"], 1)

    def test_the_same_post_twice_in_one_batch_is_new_then_existing(self):
        cur = FakeCursor()
        self.assertEqual(insert_items(cur, threads.to_row, [item("AAAAA"), item("AAAAA")]), ["new", "existing"])

    def test_empty_batch(self):
        self.assertEqual(insert_items(FakeCursor(), threads.to_row, []), [])

    def test_non_object_items_do_not_crash_the_batch(self):
        self.assertEqual(insert_items(FakeCursor(), threads.to_row, [None, 7, item("AAAAA")]), ["invalid", "invalid", "new"])


if __name__ == "__main__":
    unittest.main()
