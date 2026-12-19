"""clean_box_text turns the innerText of a whole post box into text worth embedding (it is not used by the current run)."""
import unittest

from app.processing.clean import clean_box_text


class CleanBoxTextTests(unittest.TestCase):
    def test_author_date_and_trailing_engagement_counts_are_removed(self):
        raw = "alice\n2026-05-01\n這是內文\n第二行\n12\n3\n1,742\n1.2萬\n3.4K"
        self.assertEqual(clean_box_text(raw), "這是內文\n第二行")

    def test_carousel_marker_is_removed_before_counts_so_its_last_number_is_not_mistaken_for_one(self):
        self.assertEqual(clean_box_text("alice\n2026-05-01\n內文\n1\n/\n3\n12\n5"), "內文")

    def test_topic_tag_between_author_and_date_is_kept_and_the_date_still_found(self):
        self.assertEqual(clean_box_text("alice\n#美食\n2026-05-01\n內文\n9"), "#美食\n內文")

    def test_ui_markers_are_removed(self):
        self.assertEqual(clean_box_text("alice\n2026-05-01\n正在回覆@bob\n內文\nAI 內容\n劇透\n7"), "內文")

    def test_a_date_deep_in_the_text_is_content_and_stays(self):
        self.assertEqual(clean_box_text("alice\na\nb\nc\nd\n2026-05-01\n內文"), "a\nb\nc\nd\n2026-05-01\n內文")

    def test_link_card_title_is_kept_because_it_can_carry_the_key_information(self):
        self.assertEqual(clean_box_text("alice\n2026-05-01\n內文\n某連結卡片標題\n10\n2"), "內文\n某連結卡片標題")

    def test_blank_runs_collapse_to_single_newlines(self):
        self.assertEqual(clean_box_text("alice\n2026-05-01\n\n\n\n內文\n\n\n另一段\n1"), "內文\n另一段")

    def test_empty_and_author_only_input_give_empty_text(self):
        self.assertEqual(clean_box_text(""), "")
        self.assertEqual(clean_box_text("alice"), "")

    def test_a_post_whose_whole_body_is_a_number_loses_it_as_if_it_were_a_count(self):
        # known limitation, written down so a change to it is a decision and not an accident
        self.assertEqual(clean_box_text("alice\n2026-05-01\n2026"), "")


if __name__ == "__main__":
    unittest.main()
