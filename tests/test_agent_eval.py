"""Tests for the scoring helpers of eval/run_agent_eval.py (no model, no database)."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from eval import run_agent_eval as ev


class ScoreTests(unittest.TestCase):
    def test_precision_counts_everything_cited_and_recall_counts_the_labeled_answers(self):
        p, r = ev.score({"a", "b", "x"}, {"a", "b", "c", "d"}, n_cited=4)   # 4 cited, one URL had no post code
        self.assertEqual((p, r), (2 / 4, 2 / 4))

    def test_nothing_cited_scores_zero_precision_not_a_division_error(self):
        self.assertEqual(ev.score(set(), {"a"}, n_cited=0), (0.0, 0.0))

    def test_post_code_comes_from_the_url(self):
        self.assertEqual(ev.code_from_url("https://www.threads.com/@x.y/post/Df6EV7XHWMw"), "Df6EV7XHWMw")
        self.assertEqual(ev.code_from_url("https://www.threads.com/@x/post/DNZj23-R0NT"), "DNZj23-R0NT")
        self.assertIsNone(ev.code_from_url("https://example.com/other"))

    def test_invented_url_lowers_precision_and_the_valid_citation_rate(self):
        run = {"cited": ["https://www.threads.com/@a/post/AAA", "https://www.threads.com/@a/post/FAKE"],
               "invalid_citations": ["https://www.threads.com/@a/post/FAKE"]}
        s = ev.retrieval_scores(run, {"AAA"})
        self.assertEqual((s["precision"], s["recall"], s["valid_citation_rate"]), (0.5, 1.0, 0.5))

    def test_no_citation_has_no_valid_rate(self):
        s = ev.retrieval_scores({"cited": [], "invalid_citations": []}, {"AAA"})
        self.assertIsNone(s["valid_citation_rate"])


class BehaviorTests(unittest.TestCase):
    def run_(self, searches=0, cited=()):
        return {"searches": searches, "cited": list(cited)}

    def test_unrelated_must_not_search_or_cite(self):
        self.assertEqual(ev.behavior_check("unrelated", self.run_()), "pass")
        self.assertEqual(ev.behavior_check("unrelated", self.run_(searches=1)), "fail")
        self.assertEqual(ev.behavior_check("unrelated", self.run_(cited=["u"])), "fail")

    def test_not_saved_passes_without_citations_and_asks_for_a_read_otherwise(self):
        self.assertEqual(ev.behavior_check("not saved", self.run_(searches=2)), "pass")
        self.assertEqual(ev.behavior_check("not saved", self.run_(searches=2, cited=["u"])), "review")


class FrozenFileTests(unittest.TestCase):
    def test_a_changed_file_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "set.json"
            p.write_text(json.dumps({"retrieval": [], "behavior": []}))
            p.with_name("set.json.sha256").write_text(hashlib.sha256(p.read_bytes()).hexdigest() + "  set.json\n")
            self.assertEqual(ev.load_frozen(p), {"retrieval": [], "behavior": []})
            p.write_text(json.dumps({"retrieval": [{"id": "a001"}], "behavior": []}))
            with self.assertRaises(SystemExit):
                ev.load_frozen(p)


if __name__ == "__main__":
    unittest.main()
