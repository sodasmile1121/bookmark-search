"""HTTP behaviour of the API with the database, the model and the Claude call replaced: routes, validation, auth, errors."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("SEARCH_RUN_ID", "1")   # app.api reads it at import time

import anthropic
import httpx
from fastapi.testclient import TestClient

from app import api
from app.answer import MissingCredentialsError
from app.indexing import IndexingBusy
from tests.fakes import FakeConnection, FakeCursor

client = TestClient(api.app)   # not used as a context manager, so the startup model warm-up does not run
POST = {"text": "內文 " * 100, "author": "alice", "time": "2026-05-01T10:00:00Z", "url": "https://www.threads.com/@alice/post/AAAAA"}


def good_item(code):
    return {"code": code, "url": f"https://www.threads.com/@a/post/{code}", "scrapedAt": "2026-12-10T08:30:00Z", "text": "t"}


class SearchTests(unittest.TestCase):
    def test_results_keep_the_search_order_and_skip_posts_that_are_gone(self):
        short = dict(POST, text="短內文", url="https://www.threads.com/@alice/post/BBBBB")
        with patch.object(api, "search_by_mode", return_value=[("AAAAA", 0.91234), ("GONE1", 0.7), ("BBBBB", 0.5)]), \
                patch.object(api, "get_posts", return_value={"AAAAA": POST, "BBBBB": short}):
            body = client.get("/api/search", params={"q": "測試"}).json()
        self.assertEqual([r["code"] for r in body["results"]], ["AAAAA", "BBBBB"])
        first = body["results"][0]
        self.assertEqual((first["score"], first["time"], first["author"]), (0.9123, "2026-05-01", "alice"))
        self.assertTrue(first["snippet"].endswith("…"))
        self.assertEqual(len(first["snippet"]), api.SNIPPET_CHARS + 1)
        self.assertEqual(body["results"][1]["snippet"], "短內文")      # short text gets no ellipsis
        self.assertEqual((body["run_id"], body["mode"]), (api.RUN_ID, api.SEARCH_MODE))

    def test_the_query_is_stripped_and_passed_with_the_configured_mode_run_and_k(self):
        with patch.object(api, "search_by_mode", return_value=[]) as search, patch.object(api, "get_posts", return_value={}):
            client.get("/api/search", params={"q": "  高雄美食  ", "k": 7})
        search.assert_called_once_with(api.SEARCH_MODE, "高雄美食", 7, api.RUN_ID)

    def test_bad_parameters_are_rejected_before_any_search(self):
        with patch.object(api, "search_by_mode") as search:
            for params in ({}, {"q": ""}, {"q": "x" * 201}, {"q": "a", "k": 0}, {"q": "a", "k": 21}, {"q": "a", "k": "many"}):
                with self.subTest(params=params):
                    self.assertEqual(client.get("/api/search", params=params).status_code, 422)
            search.assert_not_called()

    def test_the_search_page_is_served(self):
        r = client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/html", r.headers["content-type"])


class AnswerTests(unittest.TestCase):
    def test_summary_uses_the_posts_in_the_order_the_page_sent_and_ignores_missing_ones(self):
        posts = {"A": dict(POST, text="a"), "B": dict(POST, text="b")}
        with patch.object(api, "get_posts", return_value=posts), patch.object(api, "generate_answer", return_value="摘要 [1][2]") as gen:
            body = client.post("/api/answer", json={"q": " 問題 ", "codes": ["B", "GONE", "A"]}).json()
        self.assertEqual((body["answer"], body["used"]), ("摘要 [1][2]", 2))
        question, used = gen.call_args.args
        self.assertEqual(question, "問題")
        self.assertEqual([p["text"] for p in used], ["b", "a"])

    def test_missing_credentials_is_a_503_that_says_what_to_do(self):
        with patch.object(api, "get_posts", return_value={"A": POST}), patch.object(api, "generate_answer", side_effect=MissingCredentialsError):
            r = client.post("/api/answer", json={"q": "q", "codes": ["A"]})
        self.assertEqual(r.status_code, 503)
        self.assertIn("ant auth login", r.json()["detail"])

    def test_rejected_credentials_is_also_a_503(self):
        err = anthropic.AuthenticationError("no", response=httpx.Response(401, request=httpx.Request("POST", "https://x")), body=None)
        with patch.object(api, "get_posts", return_value={"A": POST}), patch.object(api, "generate_answer", side_effect=err):
            self.assertEqual(client.post("/api/answer", json={"q": "q", "codes": ["A"]}).status_code, 503)

    def test_any_other_api_error_is_a_502_without_leaking_details(self):
        err = anthropic.APIConnectionError(request=httpx.Request("POST", "https://x"))
        with patch.object(api, "get_posts", return_value={"A": POST}), patch.object(api, "generate_answer", side_effect=err):
            r = client.post("/api/answer", json={"q": "q", "codes": ["A"]})
        self.assertEqual(r.status_code, 502)
        self.assertEqual(r.json()["detail"], "LLM call failed: APIConnectionError")

    def test_request_limits(self):
        for body in ({"q": "", "codes": ["A"]}, {"q": "q", "codes": []}, {"q": "q", "codes": ["A"] * 11}, {"q": "x" * 201, "codes": ["A"]}):
            with self.subTest(body=str(body)[:40]):
                self.assertEqual(client.post("/api/answer", json=body).status_code, 422)


class WriteEndpointTests(unittest.TestCase):
    """/api/import and /api/index write to the database, so a secret is required."""

    def test_without_a_configured_secret_writes_are_disabled(self):
        with patch.object(api, "IMPORT_TOKEN", None):
            self.assertEqual(client.post("/api/import", json={"items": []}, headers={"X-Import-Token": "x"}).status_code, 503)
            self.assertEqual(client.post("/api/index", headers={"X-Import-Token": "x"}).status_code, 503)

    def test_a_missing_or_wrong_secret_is_a_401_and_nothing_is_written(self):
        with patch.object(api, "IMPORT_TOKEN", "s3cret"), patch.object(api, "connect") as connect, patch.object(api, "index_new_posts") as idx:
            for headers in ({}, {"X-Import-Token": "wrong"}, {"X-Import-Token": ""}):
                with self.subTest(headers=headers):
                    self.assertEqual(client.post("/api/import", json={"items": [good_item("AAAAA")]}, headers=headers).status_code, 401)
                    self.assertEqual(client.post("/api/index", headers=headers).status_code, 401)
            connect.assert_not_called()
            idx.assert_not_called()

    def test_import_reports_new_existing_and_invalid_in_request_order(self):
        fake = FakeConnection(FakeCursor(existing=[("threads", "BBBBB")]))
        items = [good_item("AAAAA"), good_item("BBBBB"), {"code": "CCCCC"}, good_item("DDDDD")]
        with patch.object(api, "IMPORT_TOKEN", "s3cret"), patch.object(api, "connect", return_value=fake):
            body = client.post("/api/import", json={"items": items}, headers={"X-Import-Token": "s3cret"}).json()
        self.assertEqual(body["statuses"], ["new", "existing", "invalid", "new"])
        self.assertEqual((body["new"], body["existing"], body["invalid"]), (2, 1, 1))

    def test_import_accepts_at_most_200_items(self):
        with patch.object(api, "IMPORT_TOKEN", "s3cret"), patch.object(api, "connect", return_value=FakeConnection()):
            r = client.post("/api/import", json={"items": [good_item("AAAAA")] * 201}, headers={"X-Import-Token": "s3cret"})
        self.assertEqual(r.status_code, 422)

    def test_index_returns_how_many_posts_were_embedded(self):
        with patch.object(api, "IMPORT_TOKEN", "s3cret"), patch.object(api, "index_new_posts", return_value=3) as idx:
            body = client.post("/api/index", headers={"X-Import-Token": "s3cret"}).json()
        self.assertEqual(body, {"run_id": api.RUN_ID, "indexed": 3})
        idx.assert_called_once_with(api.RUN_ID)

    def test_index_while_another_index_runs_answers_409_busy_instead_of_failing(self):
        with patch.object(api, "IMPORT_TOKEN", "s3cret"), patch.object(api, "index_new_posts", side_effect=IndexingBusy("busy")):
            r = client.post("/api/index", headers={"X-Import-Token": "s3cret"})
        self.assertEqual(r.status_code, 409)
        self.assertEqual((r.json()["status"], r.json()["indexed"]), ("busy", 0))
        self.assertIn("already running", r.json()["detail"])      # the extension shows this text


if __name__ == "__main__":
    unittest.main()
