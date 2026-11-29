"""
Part C - LLM + RAG over MCP, one question at a time.

The five stages the assignment asks about, each one a clearly separate step:

  1. USER QUESTION        the text the person typed
  2. LLM TOOL DECISION    the model is shown the question + the MCP tool list and
                          replies "call search(...)". It runs nothing itself.
  3. MCP TOOL INVOCATION  THIS CODE sends tools/call to the server
  4. RETRIEVED CONTEXT    the passages that come back
  5. LLM RESPONSE         a second model call, given only those passages

Guard levels (how fabrication is prevented when the answer is not in the documents):

  none    the starter's behaviour: a bare "answer using only the reference" prompt
  prompt  + a system prompt that forbids guessing and prescribes the exact refusal
          sentence, plus "never answer without retrieving first"
  full    prompt + APPLICATION-level checks BEFORE any answer is written:
            - a sufficiency check: a separate, strict model call "do these passages
              contain the answer? YES/NO"; on NO the answer is the fixed refusal and
              the answer-writing call never happens, so nothing can be invented;
            - optionally a distance gate (`max_distance`). Retrieval always returns
              the top-k even when nothing is relevant, and on this corpus distance
              alone did not separate answerable from unanswerable questions
              (see part_c --calibrate), so the gate is off unless you calibrate it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession

from client.llm import LLM

REFUSAL = "I don't have that information in the cafe documents."

TOOL_SYSTEM = (
    "You are the assistant of a cafe called The Wandering Kettle. You know nothing about the cafe "
    "yourself. For ANY question about the cafe, call the `search` tool first."
)

GROUNDED_SYSTEM = (
    "You answer questions about a cafe called The Wandering Kettle using ONLY the reference passages "
    "you are given.\n"
    "Rules:\n"
    "1. Use only facts that are written in the passages. Never use outside knowledge.\n"
    "2. Never guess prices, opening hours, phone numbers, policies or menu items.\n"
    f"3. If the passages do not contain the answer, reply with exactly: {REFUSAL}\n"
    "4. If the passages answer only part of the question, answer that part and say which part is not covered.\n"
    "5. Finish with the source file name(s) you used."
)


JUDGE_SYSTEM = (
    "You are a strict relevance judge. You are given a question and reference passages. "
    "Reply with exactly YES if the passages contain the information needed to answer the question "
    "(fully or in part). Reply with exactly NO if they do not. Reply with one word only."
)


def to_ollama_format(tools: list) -> list[dict]:
    """Repack MCP tool definitions (name, description, inputSchema) as function-calling tools."""
    return [
        {"type": "function",
         "function": {"name": t.name, "description": t.description or "", "parameters": t.input_schema}}
        for t in tools
    ]


@dataclass
class RagResult:
    question: str
    tool_call: dict | None = None
    forced_search: bool = False          # the app had to run the search itself
    observation: str = ""
    best_distance: float | None = None
    gate_blocked: bool = False
    judged_sufficient: bool | None = None
    answer: str = ""
    notes: list[str] = field(default_factory=list)


def best_distance(observation: str) -> float | None:
    values = [float(x) for x in re.findall(r"distance: ([\d.]+)", observation)]
    return min(values) if values else None


async def answer_question(
    session: ClientSession,
    llm: LLM,
    question: str,
    guard: str = "full",
    max_distance: float | None = None,
    log=print,
) -> RagResult:
    assert guard in ("none", "prompt", "full")
    res = RagResult(question)
    tools = to_ollama_format((await session.list_tools()).tools)
    valid_names = {t["function"]["name"] for t in tools}

    log(f"  [1] USER QUESTION       {question}")

    # ---- 2. the LLM decides -------------------------------------------------
    messages: list[dict] = []
    if guard != "none":
        messages.append({"role": "system", "content": TOOL_SYSTEM})
    messages.append({"role": "user", "content": question})
    reply = llm.chat(messages, tools)

    call = reply.tool_calls[0] if reply.tool_calls else None
    if call and call.name in valid_names and isinstance(call.arguments, dict):
        log(f"  [2] LLM TOOL DECISION   {call.name}({call.arguments})")
        res.tool_call = {"name": call.name, "arguments": call.arguments}
    elif guard == "none":
        # Starter behaviour: no tool chosen -> whatever text came back is the answer.
        log("  [2] LLM TOOL DECISION   (no tool chosen) -> the model answers from memory")
        res.answer = reply.content
        log(f"  [5] LLM RESPONSE        {res.answer}")
        return res
    else:
        # Safeguard: a cafe question is never answered without retrieval.
        res.forced_search = True
        res.tool_call = {"name": "search", "arguments": {"query": question, "top_k": 3}}
        res.notes.append("model chose no/invalid tool; the application ran search(question) itself")
        log("  [2] LLM TOOL DECISION   (no valid tool chosen) -> application forces search(question)")

    # ---- 3. THIS code calls the MCP tool -----------------------------------
    log(f"  [3] MCP TOOL INVOCATION tools/call {res.tool_call['name']} {res.tool_call['arguments']}")
    result = await session.call_tool(res.tool_call["name"], res.tool_call["arguments"])
    res.observation = result.content[0].text if result.content else ""
    if result.is_error:
        res.notes.append("tool returned isError=true")

    # ---- 4. the retrieved context ------------------------------------------
    res.best_distance = best_distance(res.observation)
    first = res.observation.splitlines()[0] if res.observation else "(empty)"
    log(f"  [4] RETRIEVED CONTEXT   {len(res.observation)} chars, best distance={res.best_distance}; first hit: {first}")

    # application-level checks (guard=full): run BEFORE the answer is written
    if guard == "full":
        if max_distance is not None and (res.best_distance is None or res.best_distance > max_distance):
            res.gate_blocked = True
            res.notes.append(f"distance gate: best {res.best_distance} > {max_distance}")
        else:
            verdict = llm.chat(
                [{"role": "system", "content": JUDGE_SYSTEM},
                 {"role": "user", "content": f"[Reference]\n{res.observation}\n\n[Question]\n{question}\n\n[Verdict]"}],
                None,
            ).content.strip().upper()
            res.judged_sufficient = verdict.startswith("YES")
            log(f"      sufficiency check: do the passages contain the answer? -> {verdict[:12]!r}")
            if not res.judged_sufficient:
                res.gate_blocked = True
                res.notes.append("sufficiency check said NO; answer-writing call skipped")
        if res.gate_blocked:
            res.answer = REFUSAL
            log(f"  [5] LLM RESPONSE        (answer call skipped by guard) {res.answer}")
            return res

    # ---- 5. the LLM writes the answer from the context ---------------------
    prompt = (
        "Answer the question using only the reference material below.\n\n"
        f"[Reference]\n{res.observation}\n\n"
        f"[Question]\n{question}\n\n"
        "[Answer]"
    )
    final_messages: list[dict] = []
    if guard != "none":
        final_messages.append({"role": "system", "content": GROUNDED_SYSTEM})
    final_messages.append({"role": "user", "content": prompt})
    res.answer = llm.chat(final_messages, None).content.strip()
    log(f"  [5] LLM RESPONSE        {res.answer}")
    return res
