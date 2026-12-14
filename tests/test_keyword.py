import unittest

from app.keyword import BM25Index, tokenize


class TokenizeTests(unittest.TestCase):
    def test_ascii_words_are_lowercased(self):
        self.assertEqual(tokenize("Career Fairs, MCP agent"), ["career", "fairs", "mcp", "agent"])

    def test_chinese_becomes_overlapping_bigrams(self):
        self.assertEqual(tokenize("拍謝少年"), ["拍謝", "謝少", "少年"])

    def test_single_cjk_character_is_kept(self):
        self.assertEqual(tokenize("好"), ["好"])

    def test_mixed_text(self):
        self.assertEqual(tokenize("AI寫code"), ["ai", "code", "寫"])

    def test_digits_and_codes_stay_whole(self):
        self.assertEqual(tokenize("NOVSHO11 designed-to-scale"), ["novsho11", "designed", "to", "scale"])

    def test_punctuation_and_emoji_are_ignored(self):
        self.assertEqual(tokenize("好吃！！😍"), ["好吃"])


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.codes = ["a", "b", "c", "d"]
        self.texts = [
            "拍謝少年 打狗祭 演唱會",
            "高雄 咖啡廳 推薦 咖啡廳 咖啡廳",
            "career fairs and internships",
            "今天天氣很好 去爬山",
        ]
        self.index = BM25Index(self.codes, self.texts)

    def test_exact_proper_noun_ranks_first(self):
        self.assertEqual(self.index.search("拍謝少年", 3)[0][0], "a")
        self.assertEqual(self.index.search("career fairs", 3)[0][0], "c")

    def test_documents_without_any_matching_term_are_not_returned(self):
        codes = [c for c, _ in self.index.search("拍謝少年", 10)]
        self.assertEqual(codes, ["a"])

    def test_unknown_query_returns_nothing(self):
        self.assertEqual(self.index.search("zzzzzz", 5), [])

    def test_rare_term_outweighs_common_term(self):
        index = BM25Index(["x", "y", "z"], ["rare common", "common", "common common"])
        self.assertEqual(index.search("rare common", 3)[0][0], "x")

    def test_repeated_term_helps_but_with_diminishing_returns(self):
        index = BM25Index(["one", "three", "ten"], ["咖啡", "咖啡 咖啡 咖啡", " ".join(["咖啡"] * 10)])
        s = dict(index.search("咖啡", 3))
        self.assertLess(s["one"], s["three"])
        self.assertLess(s["three"], s["ten"])
        self.assertLess(s["ten"] - s["three"], s["three"] - s["one"])

    def test_scores_are_positive_even_for_very_common_terms(self):
        index = BM25Index(["p", "q"], ["common word", "common word"])
        self.assertTrue(all(score > 0 for _, score in index.search("common", 2)))

    def test_top_k_is_respected(self):
        self.assertEqual(len(self.index.search("咖啡廳 推薦 拍謝少年", 1)), 1)

    def test_coverage_gate_drops_posts_that_match_only_a_generic_term(self):
        index = BM25Index(["target", "generic"], ["雙11 優惠 蝦皮 折扣碼", "生日 優惠 蛋糕"])
        # query terms: 雙十 十一 一優 優惠 -> the generic post matches only "優惠" (1 of 4)
        self.assertIn("generic", [c for c, _ in index.search("雙十一優惠", 5)])
        self.assertNotIn("generic", [c for c, _ in index.search("雙十一優惠", 5, min_coverage=0.5)])

    def test_coverage_gate_keeps_posts_that_match_enough_terms(self):
        index = BM25Index(["a", "b"], ["career fairs in boston", "fairs only"])
        kept = [c for c, _ in index.search("career fairs", 5, min_coverage=1.0)]
        self.assertEqual(kept, ["a"])

    def test_coverage_gate_is_off_by_default(self):
        index = BM25Index(["a"], ["only one of the words"])
        self.assertEqual(len(index.search("only zzz yyy xxx", 5)), 1)

    def test_empty_index_does_not_crash(self):
        self.assertEqual(BM25Index([], []).search("anything", 5), [])


if __name__ == "__main__":
    unittest.main()
