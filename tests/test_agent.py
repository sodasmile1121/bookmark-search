"""Tests for app/agent.py with fakes in place of the model and the MCP server: no API calls, no cost.

The three outside pieces are replaced (the model call, the MCP session, the stdio connection), so the loop
itself runs for real. This is how branches a live call can hardly trigger (max_tokens, refusal, the turn limit,
a failing tool) get exercised.
"""
import copy
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from unittest.mock import patch

from app import agent

URL = "https://www.threads.com/@a/post/ABC"
POST = f'<posts><post n="1" author="a" date="2026-01-01" url="{URL}" score="0.9">hello</post></posts>'


def text(t):
    return NS(type="text", text=t)


def thinking():
    return NS(type="thinking", thinking="", signature="sig")


def tool_use(id, query="q"):
    return NS(type="tool_use", id=id, name="search_saved_posts", input={"query": query})


def response(stop_reason, *content):
    return NS(stop_reason=stop_reason, content=list(content), usage=NS(input_tokens=10, output_tokens=5))


def tool_reply(t=POST, is_error=False):
    return NS(content=[NS(type="text", text=t)], is_error=is_error)


class AgentTestCase(unittest.IsolatedAsyncioTestCase):
    async def run_agent(self, responses, call_tool=None):
        """Run the real loop. `responses` are what the fake model says, in order."""
        queue = list(responses)
        self.requests = []   # the messages sent on each model call (deep-copied, the loop keeps mutating them)
        self.tool_calls = []

        async def fake_call_model(client, tools, messages):
            self.requests.append(copy.deepcopy(messages))
            return queue.pop(0)

        async def default_call_tool(name, args):
            self.tool_calls.append((name, args))
            return tool_reply()

        handler = call_tool or default_call_tool

        class FakeSession:
            def __init__(self, r, w):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def initialize(self):
                pass

            async def list_tools(self):
                tool = NS(name="search_saved_posts", description="d", input_schema={"type": "object"})
                return NS(tools=[tool])

            async def call_tool(self, name, args):
                return await handler(name, args)

        @asynccontextmanager
        async def fake_stdio(params):
            yield (None, None)

        with patch.object(agent, "_call_model", fake_call_model), \
                patch.object(agent, "ClientSession", FakeSession), \
                patch.object(agent, "stdio_client", fake_stdio), \
                patch.object(agent.anthropic, "AsyncAnthropic", lambda: object()):
            return await agent.run_agent("question")


class EndTurnTests(AgentTestCase):
    async def test_text_blocks_are_joined_and_thinking_is_ignored(self):
        r = await self.run_agent([response("end_turn", thinking(), text("甲"), text("乙"))])
        self.assertEqual(r.answer, "甲乙")
        self.assertEqual(r.ended_by, "end_turn")
        self.assertEqual(len(r.steps), 1)
        self.assertEqual((r.steps[0].input_tokens, r.steps[0].output_tokens), (10, 5))


class ToolUseTests(AgentTestCase):
    async def test_search_then_answer(self):
        r = await self.run_agent([
            response("tool_use", thinking(), tool_use("t1", "AI 寫 code")),
            response("end_turn", text(f"見 {URL}")),
        ])
        self.assertEqual(self.tool_calls, [("search_saved_posts", {"query": "AI 寫 code"})])
        self.assertEqual(r.ended_by, "end_turn")
        self.assertEqual(r.retrieved_urls, {URL})
        self.assertEqual(r.steps[0].tool_calls, [{"name": "search_saved_posts", "input": {"query": "AI 寫 code"},
                                                  "is_error": False, "result_chars": len(POST)}])
        self.assertEqual(r.steps[1].tool_calls, [])

    async def test_assistant_turn_is_echoed_and_result_matches_its_id(self):
        await self.run_agent([response("tool_use", thinking(), tool_use("t1")), response("end_turn", text("ok"))])
        second = self.requests[1]
        self.assertEqual([m["role"] for m in second], ["user", "assistant", "user"])
        self.assertEqual([b.type for b in second[1]["content"]], ["thinking", "tool_use"])   # nothing dropped
        result = second[2]["content"][0]
        self.assertEqual((result["type"], result["tool_use_id"], result["is_error"]), ("tool_result", "t1", False))
        self.assertEqual(result["content"], POST)

    async def test_several_tool_uses_in_one_turn_share_one_user_message(self):
        await self.run_agent([
            response("tool_use", tool_use("t1", "a"), tool_use("t2", "b")),
            response("end_turn", text("ok")),
        ])
        self.assertEqual(len(self.tool_calls), 2)
        last = self.requests[1][-1]
        self.assertEqual(last["role"], "user")
        self.assertEqual([b["tool_use_id"] for b in last["content"]], ["t1", "t2"])

    async def test_empty_tool_result_is_replaced_by_a_placeholder(self):
        async def empty(name, args):
            return tool_reply("")
        await self.run_agent([response("tool_use", tool_use("t1")), response("end_turn", text("ok"))], empty)
        self.assertEqual(self.requests[1][-1]["content"][0]["content"], "(empty result)")

    async def test_tool_that_raises_does_not_crash_the_loop(self):
        async def boom(name, args):
            raise ConnectionError("boom")
        r = await self.run_agent([response("tool_use", tool_use("t1")), response("end_turn", text("沒找到"))], boom)
        result = self.requests[1][-1]["content"][0]
        self.assertTrue(result["is_error"])
        self.assertIn("boom", result["content"])
        self.assertEqual(r.ended_by, "end_turn")
        self.assertTrue(r.steps[0].tool_calls[0]["is_error"])
        self.assertEqual(r.retrieved_urls, set())

    async def test_error_result_from_the_tool_is_flagged_and_its_urls_are_not_collected(self):
        async def failed(name, args):
            return tool_reply(POST, is_error=True)
        r = await self.run_agent([response("tool_use", tool_use("t1")), response("end_turn", text("ok"))], failed)
        self.assertTrue(self.requests[1][-1]["content"][0]["is_error"])
        self.assertEqual(r.retrieved_urls, set())

    async def test_tool_use_stop_reason_without_a_tool_use_block_is_an_error(self):
        with self.assertRaises(RuntimeError):
            await self.run_agent([response("tool_use", text("我來搜尋"))])


class OtherStopReasonTests(AgentTestCase):
    async def test_max_tokens_keeps_the_partial_text_and_marks_it(self):
        r = await self.run_agent([response("max_tokens", thinking(), text("寫到一半"))])
        self.assertTrue(r.answer.startswith("寫到一半"))
        self.assertIn("截斷", r.answer)
        self.assertEqual(r.ended_by, "max_tokens")

    async def test_max_tokens_without_text_gives_an_explanation_not_an_empty_answer(self):
        r = await self.run_agent([response("max_tokens", thinking())])
        self.assertTrue(r.answer)
        self.assertEqual(r.ended_by, "max_tokens")

    async def test_max_tokens_does_not_run_a_possibly_truncated_tool_call(self):
        r = await self.run_agent([response("max_tokens", tool_use("t1"))])
        self.assertEqual(self.tool_calls, [])
        self.assertEqual(r.ended_by, "max_tokens")

    async def test_refusal_stops_without_retrying(self):
        r = await self.run_agent([response("refusal")])
        self.assertEqual(r.ended_by, "refusal")
        self.assertEqual(len(self.requests), 1)
        self.assertTrue(r.answer)

    async def test_unknown_stop_reason_fails_loudly(self):
        with self.assertRaises(RuntimeError):
            await self.run_agent([response("pause_turn")])


class TurnLimitTests(AgentTestCase):
    def searching_forever(self):
        return [response("tool_use", tool_use(f"t{i}", f"q{i}")) for i in range(1, agent.MAX_TURNS + 1)]

    async def test_one_extra_call_forces_an_answer(self):
        r = await self.run_agent(self.searching_forever() + [response("end_turn", text("盡力回答"))])
        self.assertEqual(len(self.requests), agent.MAX_TURNS + 1)
        self.assertEqual(len(r.steps), agent.MAX_TURNS + 1)
        self.assertEqual(r.answer, "盡力回答")
        self.assertEqual(r.ended_by, "max_turns")

    async def test_the_budget_note_joins_the_last_user_message_after_the_tool_results(self):
        await self.run_agent(self.searching_forever() + [response("end_turn", text("ok"))])
        final_user = self.requests[-1][-1]
        self.assertEqual(final_user["role"], "user")
        kinds = [b["type"] for b in final_user["content"]]
        self.assertEqual(kinds, ["tool_result", "text"])   # tool_result blocks first, then the note
        self.assertIn("搜尋次數已用完", final_user["content"][-1]["text"])
        earlier = self.requests[agent.MAX_TURNS - 1][-1]    # the calls before the limit carry no note
        self.assertEqual([b["type"] for b in earlier["content"]], ["tool_result"])

    async def test_a_model_that_still_wants_tools_gets_a_fallback_message(self):
        r = await self.run_agent(self.searching_forever() + [response("tool_use", tool_use("tx"))])
        self.assertEqual(r.ended_by, "max_turns")
        self.assertIn("搜尋上限", r.answer)


class CitedUrlsTests(unittest.TestCase):
    def test_full_width_punctuation_and_trailing_periods_are_not_part_of_the_url(self):
        answer = "見 https://www.threads.com/@a/post/ABC。也見（https://www.threads.com/@b/post/XYZ）和 https://x.com/q."
        self.assertEqual(agent.cited_urls(answer), {
            "https://www.threads.com/@a/post/ABC", "https://www.threads.com/@b/post/XYZ", "https://x.com/q"})

    def test_no_urls(self):
        self.assertEqual(agent.cited_urls("收藏裡沒有找到"), set())

    def test_url_regex_matches_the_format_the_mcp_tool_emits(self):
        self.assertEqual(agent.URL_RE.findall(POST), [URL])


if __name__ == "__main__":
    unittest.main()
