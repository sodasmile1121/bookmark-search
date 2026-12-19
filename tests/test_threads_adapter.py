"""The Threads adapter is the gate for everything stored in raw_posts: it must accept good items and turn every kind of bad
item into a ValueError (never another exception), because the importers count ValueError as 'invalid' and carry on."""
import unittest
from datetime import timedelta

from app.adapters import threads


def good(**changes):
    item = {"code": "Df6EV7XHWMw", "url": "https://www.threads.com/@a/post/Df6EV7XHWMw", "scrapedAt": "2026-12-10T08:30:00.000Z",
            "text": "內文", "author": "a"}
    item.update(changes)
    return item


class AcceptTests(unittest.TestCase):
    def test_a_good_item_becomes_a_row_and_the_payload_is_kept_whole(self):
        item = good(extra={"anything": [1, 2]})
        row = threads.to_row(item)
        self.assertEqual((row["source"], row["external_id"], row["url"]), ("threads", "Df6EV7XHWMw", item["url"]))
        self.assertEqual(row["payload"], item)

    def test_z_suffix_and_explicit_offset_both_parse_to_aware_timestamps(self):
        z = threads.to_row(good(scrapedAt="2026-12-10T08:30:00Z"))["scraped_at"]
        plus8 = threads.to_row(good(scrapedAt="2026-12-10T16:30:00+08:00"))["scraped_at"]
        self.assertEqual(z.utcoffset(), timedelta(0))
        self.assertEqual(z, plus8)

    def test_codes_may_contain_dash_and_underscore(self):
        self.assertEqual(threads.to_row(good(code="DNZj23-R0NT", url="https://www.threads.com/@a/post/DNZj23-R0NT"))["external_id"], "DNZj23-R0NT")


class RejectTests(unittest.TestCase):
    def assertInvalid(self, item):
        with self.assertRaises(ValueError):
            threads.to_row(item)

    def test_missing_fields(self):
        for key in ("code", "url", "scrapedAt"):
            with self.subTest(missing=key):
                item = good(); del item[key]
                self.assertInvalid(item)
        self.assertInvalid(good(code=""))

    def test_code_format(self):
        for bad in ("abc", "has space1", "a" * 33, "bad/code1", 12345678, ["Df6EV7XHWMw"]):
            with self.subTest(code=bad):
                self.assertInvalid(good(code=bad))

    def test_url_must_be_a_threads_com_https_address(self):
        for bad in ("http://www.threads.com/@a/post/Df6EV7XHWMw", "https://example.com/@a/post/Df6EV7XHWMw",
                    "https://www.threads.com.evil.example/x", "www.threads.com/@a", 5):
            with self.subTest(url=bad):
                self.assertInvalid(good(url=bad))

    def test_scraped_at_must_be_an_iso_string(self):
        for bad in ("yesterday", "2026-13-45T99:00:00Z", 1765355400, ["2026-12-10T08:30:00Z"], {"a": 1}):
            with self.subTest(scrapedAt=bad):
                self.assertInvalid(good(scrapedAt=bad))

    def test_oversized_field_is_rejected(self):
        self.assertInvalid(good(text="x" * (threads.MAX_FIELD_CHARS + 1)))
        threads.to_row(good(text="x" * threads.MAX_FIELD_CHARS))   # exactly at the cap is fine

    def test_an_item_that_is_not_an_object_is_invalid_not_a_crash(self):
        for bad in (None, "text", 5, ["a"]):
            with self.subTest(item=bad):
                self.assertInvalid(bad)


if __name__ == "__main__":
    unittest.main()
