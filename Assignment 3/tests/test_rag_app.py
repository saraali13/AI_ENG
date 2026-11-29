"""Part C pipeline: stages and the anti-fabrication guards."""
from types import SimpleNamespace

from client.llm import LLMReply, ScriptedLLM, ToolCall
from client.rag_app import REFUSAL, answer_question
from tests.test_agent import FakeSession, HIT

quiet = lambda *_: None


async def test_normal_flow_has_two_answer_stages():
    llm = ScriptedLLM([LLMReply(tool_calls=[ToolCall("search", {"query": "dog"})]),   # decision
                       LLMReply(content="YES"),                                        # judge
                       LLMReply(content="Dogs: terrace only. (faq.txt)")])             # answer
    r = await answer_question(FakeSession(), llm, "dog?", guard="full", log=quiet)
    assert r.answer.startswith("Dogs") and not r.gate_blocked and r.judged_sufficient


async def test_sufficiency_check_no_blocks_the_answer_call():
    llm = ScriptedLLM([LLMReply(tool_calls=[ToolCall("search", {"query": "phone"})]),
                       LLMReply(content="NO"),
                       LLMReply(content="It is 555-0100.")])         # would be a fabrication
    r = await answer_question(FakeSession(), llm, "phone number?", guard="full", log=quiet)
    assert r.answer == REFUSAL and r.gate_blocked
    assert len(llm.calls) == 2                                       # the answer call never happened


async def test_distance_gate():
    llm = ScriptedLLM([LLMReply(tool_calls=[ToolCall("search", {"query": "x"})]), LLMReply(content="made up")])
    r = await answer_question(FakeSession(), llm, "x?", guard="full", max_distance=0.1, log=quiet)
    assert r.answer == REFUSAL and r.best_distance == 0.2


async def test_no_tool_chosen_forces_retrieval_when_guarded():
    s = FakeSession()
    llm = ScriptedLLM([LLMReply(content="Open 24h!"), LLMReply(content="YES"), LLMReply(content="From faq.")])
    r = await answer_question(s, llm, "hours?", guard="full", log=quiet)
    assert r.forced_search and s.calls and s.calls[0][0] == "search"


async def test_unguarded_baseline_lets_the_model_answer_from_memory():
    llm = ScriptedLLM([LLMReply(content="Open 24h!")])
    r = await answer_question(FakeSession(), llm, "hours?", guard="none", log=quiet)
    assert r.answer == "Open 24h!" and r.tool_call is None
