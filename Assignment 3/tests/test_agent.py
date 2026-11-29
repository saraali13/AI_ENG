"""
Tests for the ReAct loop's safeguards. A ScriptedLLM plays a model that behaves
badly on purpose; a FakeSession plays the MCP server. No Ollama, no embeddings.
"""
from types import SimpleNamespace

import pytest

from agent.react import MAX_OBSERVATION_CHARS, run_agent
from client.llm import LLMReply, ScriptedLLM, ToolCall

SEARCH_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"},
                   "source": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
    "required": ["query"],
}
HIT = "[1] source: faq.txt | section: ANIMALS | distance: 0.200\nDogs are welcome on the small terrace."


class FakeSession:
    def __init__(self, reply=HIT, is_error=False, raises=None):
        self.reply, self.is_error, self.raises, self.calls = reply, is_error, raises, []

    async def list_tools(self):
        return SimpleNamespace(tools=[SimpleNamespace(
            name="search", description="search", input_schema=SEARCH_SCHEMA)])

    async def call_tool(self, name, args):
        self.calls.append((name, args))
        if self.raises:
            raise self.raises
        return SimpleNamespace(content=[SimpleNamespace(text=self.reply)], is_error=self.is_error)


_DEFAULT = object()


def call(name="search", arguments=_DEFAULT, thought="need info"):
    # a sentinel, so that arguments=None really sends None to the agent
    return LLMReply(thinking=thought, tool_calls=[ToolCall(name, {"query": "x"} if arguments is _DEFAULT else arguments)])


FINAL = LLMReply(content="Confirmed: terrace for dogs (faq.txt, ANIMALS).\nNot confirmed: cats.\nSources: faq.txt")
quiet = lambda *_: None


async def run(llm, session=None, **kw):
    return await run_agent(session or FakeSession(), llm, "q", log=quiet, **kw)


async def test_happy_path_search_then_answer():
    r = await run(ScriptedLLM([call(), FINAL]))
    assert r.stopped_because == "final_answer" and len(r.steps) == 2
    assert r.steps[0].status == "ok" and r.steps[1].status == "final"
    assert r.evidence == [("faq.txt", "ANIMALS")] and r.warnings == []


async def test_history_is_kept_and_passed_back():
    llm = ScriptedLLM([call(), FINAL])
    await run(llm)
    second_call_messages = llm.calls[1]
    roles = [m["role"] for m in second_call_messages]
    assert roles == ["system", "user", "assistant", "tool"]          # tool call + observation are in the history
    assert second_call_messages[2]["tool_calls"][0]["function"]["name"] == "search"
    assert "Dogs are welcome" in second_call_messages[3]["content"]


async def test_unknown_tool_is_reported_not_executed():
    s = FakeSession()
    llm = ScriptedLLM([call("delete_everything"), call(), FINAL])
    r = await run(llm, s)
    assert r.steps[0].status == "invalid_tool" and s.calls == [("search", {"query": "x"})]
    assert "Available tools: search" in llm.calls[1][-1]["content"]   # the model is told what exists
    assert r.stopped_because == "final_answer"


@pytest.mark.parametrize("bad", ["{not json", "[1, 2]", 42, None])
async def test_malformed_arguments_are_rejected(bad):
    s = FakeSession()
    r = await run(ScriptedLLM([call(arguments=bad), call(), FINAL]), s)
    assert r.steps[0].status == "bad_arguments" and len(s.calls) == 1


async def test_json_string_arguments_are_accepted():
    s = FakeSession()
    r = await run(ScriptedLLM([call(arguments='{"query": "dog"}'), FINAL]), s)
    assert r.steps[0].status == "ok" and s.calls == [("search", {"query": "dog"})]


async def test_missing_required_argument():
    r = await run(ScriptedLLM([call(arguments={"top_k": 3}), call(), FINAL]))
    assert r.steps[0].status == "bad_arguments" and "query" in r.steps[0].observation


async def test_wrong_type_is_rejected_but_numeric_string_is_coerced():
    s = FakeSession()
    r = await run(ScriptedLLM([call(arguments={"query": 5}), call(arguments={"query": "a", "top_k": "3"}), FINAL]), s)
    assert r.steps[0].status == "bad_arguments"
    assert r.steps[1].status == "ok" and s.calls[0][1]["top_k"] == 3 and "coerced" in r.steps[1].note


async def test_tool_error_result_becomes_an_observation():
    r = await run(ScriptedLLM([call(), FINAL]), FakeSession(reply="top_k must be between 1 and 10", is_error=True))
    assert r.steps[0].status == "tool_error" and r.steps[0].observation.startswith("TOOL ERROR")
    assert r.evidence == []


async def test_exception_in_transport_is_survived():
    llm = ScriptedLLM([call(), call(arguments={"query": "y"}), FINAL])
    r = await run(llm, FakeSession(raises=ConnectionError("server died")))
    assert r.steps[0].status == "tool_error" and "server died" in r.steps[0].observation


async def test_duplicate_call_is_not_executed_twice():
    s = FakeSession()
    r = await run(ScriptedLLM([call(), call(), FINAL]), s)
    assert r.steps[1].status == "duplicate" and len(s.calls) == 1


async def test_max_steps_gives_safe_stop_and_no_invented_answer():
    llm = ScriptedLLM([call(arguments={"query": f"q{i}"}) for i in range(20)])
    r = await run(llm, max_steps=4)
    assert r.stopped_because == "max_steps" and len(r.steps) == 4
    assert "will not guess" in r.answer and "faq.txt (ANIMALS)" in r.answer


async def test_consecutive_failures_stop_the_loop():
    r = await run(ScriptedLLM([call("nope")]), max_steps=10)
    assert r.stopped_because == "too_many_failures" and len(r.steps) == 3


async def test_answer_without_evidence_is_rejected_then_stops():
    llm = ScriptedLLM([LLMReply(content="Open 9 to 5 (from memory).")])
    r = await run(llm)
    assert r.steps[0].status == "no_evidence" and r.stopped_because == "too_many_failures"
    assert "from memory" not in r.answer


async def test_answer_without_evidence_can_recover_after_pushback():
    llm = ScriptedLLM([LLMReply(content="Open 9 to 5."), call(), FINAL])
    r = await run(llm)
    assert r.steps[0].status == "no_evidence" and r.stopped_because == "final_answer"


async def test_grounding_check_flags_citing_unretrieved_file():
    llm = ScriptedLLM([call(), LLMReply(content="Yes. Sources: faq.txt, ghost.txt")])
    r = await run(llm)
    assert any("ghost.txt" in w for w in r.warnings)


async def test_llm_exceptions_are_survived_then_stop():
    class Broken:
        label = "broken"
        def chat(self, *_): raise RuntimeError("ollama down")
    r = await run(Broken())
    assert r.stopped_because == "llm_error"


async def test_long_observation_is_truncated():
    r = await run(ScriptedLLM([call(), FINAL]), FakeSession(reply=HIT + "\n" + "x" * 10_000))
    assert len(r.steps[0].observation) < MAX_OBSERVATION_CHARS + 100 and "truncated" in r.steps[0].observation


async def test_only_first_of_multiple_calls_is_run():
    two = LLMReply(tool_calls=[ToolCall("search", {"query": "a"}), ToolCall("search", {"query": "b"})])
    s = FakeSession()
    r = await run(ScriptedLLM([two, FINAL]), s)
    assert s.calls == [("search", {"query": "a"})] and "only the first" in r.steps[0].note
