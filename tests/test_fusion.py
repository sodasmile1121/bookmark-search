import unittest

from app.fusion import rrf


class RRFTests(unittest.TestCase):
    def test_score_is_one_over_k_plus_rank(self):
        out = dict(rrf([[("a", 0.9), ("b", 0.5)]], k=60))
        self.assertAlmostEqual(out["a"], 1 / 61)
        self.assertAlmostEqual(out["b"], 1 / 62)

    def test_agreement_between_rankings_wins(self):
        vector = [("x", 0.9), ("shared", 0.8)]
        keyword = [("y", 12.0), ("shared", 3.0)]
        self.assertEqual(rrf([vector, keyword])[0][0], "shared")

    def test_raw_scores_are_ignored_only_ranks_matter(self):
        a = rrf([[("p", 0.99), ("q", 0.01)], [("q", 1000.0), ("p", 0.001)]])
        b = rrf([[("p", 5.0), ("q", 4.9)], [("q", 2.0), ("p", 1.0)]])
        self.assertEqual([c for c, _ in a], [c for c, _ in b])

    def test_a_post_found_by_only_one_ranking_is_still_returned(self):
        codes = [c for c, _ in rrf([[("only_vector", 1.0)], [("only_keyword", 1.0)]])]
        self.assertCountEqual(codes, ["only_vector", "only_keyword"])

    def test_first_place_in_both_beats_everything(self):
        out = rrf([[("a", 1), ("b", 1), ("c", 1)], [("a", 1), ("c", 1), ("b", 1)]])
        self.assertEqual(out[0][0], "a")

    def test_empty_inputs(self):
        self.assertEqual(rrf([]), [])
        self.assertEqual(rrf([[], []]), [])

    def test_ties_are_deterministic_first_seen_order(self):
        out = rrf([[("a", 1)], [("b", 1)]])
        self.assertEqual([c for c, _ in out], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
