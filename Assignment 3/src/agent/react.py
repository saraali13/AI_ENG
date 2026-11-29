"""
Part D - an iterative ReAct agent, written out in full.

No agent framework is used; the loop below IS the agent.

    ReAct = Reason + Act, repeated:

      THOUGHT       the LLM works out what is still missing        (reasoning / decision)
      ACTION        the LLM picks ONE tool and its arguments       (reasoning / decision)
                    ... or decides it has enough and writes the final answer
      EXECUTION     THIS CODE (not the LLM) runs the tool over MCP
      OBSERVATION   the tool result is appended to the history and shown to the
                    LLM at the next iteration, which decides what to do next

Who does what
    LLM   : chooses an action. It never runs anything.
    Agent : validates the choice, calls the MCP tool, records the result, enforces limits.
    MCP   : standardises how the tool is discovered (tools/list) and invoked (tools/call).
    Tool  : does the actual work (vector search over ChromaDB).

Safeguards in this file (each is exercised by tests/test_agent.py)
    - MAX_STEPS: the loop cannot run forever; hitting it returns a safe message
    - unknown tool name       -> error observation listing the valid names
    - malformed arguments     -> unparseable JSON / wrong types / missing fields are caught
                                 against the tool's own inputSchema and reported back
    - tool errors             -> isError results, exceptions and timeouts become observations
    - duplicate calls         -> an identical repeat is not re-run; the model is told
    - too many consecutive failures -> stop instead of spinning
    - no evidence, no answer  -> an answer before any successful retrieval is rejected
    - grounding check         -> the final answer's cited files must have been retrieved
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from jsonschema import Draft202012Validator
from mcp import ClientSession

from client.llm import LLM, LLMReply
from client.rag_app import to_ollama_format

MAX_STEPS = 8                 # iterations of the loop
MAX_CONSECUTIVE_FAILURES = 3  # bad actions in a row before giving up
MAX_FINALISE_ATTEMPTS = 2     # extra tries when the model ends with an empty answer
FINALISE_PROMPT = (
    "You have enough evidence. Write the final answer NOW as plain text, with no tool call, "
    "using exactly this format:\n"
    "Confirmed (with source file and section for each point):\n- ...\n"
    "Not confirmed / not found in the documents:\n- ...\n"
    "Sources: <file names>"
)
TOOL_TIMEOUT_S = 60
MAX_OBSERVATION_CHARS = 3500  # keeps the history (context window) from growing without bound

SYSTEM_PROMPT = """You are a research agent for a cafe called The Wandering Kettle, working in a ReAct loop.
You know NOTHING about the cafe yourself: every fact must come from the tools.

At each turn do exactly one of:
  (a) Call ONE tool to get information that is still missing. First say, in one sentence,
      what is missing and why this call will help.
  (b) When you have enough evidence, write the final answer with NO tool call.

How to work:
- Split a multi-part question into its parts and look each one up. Use a separate, specific search per part.
- Read every result. If a result does not mention something the user asked about, do NOT assume.
  Search once more with a narrower query (the `source` argument limits a search to one file).
  If it is still absent, treat it as NOT CONFIRMED.
- Never invent prices, menu items, policies or opening hours. Never answer from memory.
- Do not repeat a call you have already made, and do not search again for something you already have.
- You have a LIMITED number of steps. As soon as every part of the question has evidence (or a narrower
  search found nothing), write the final answer instead of searching more.

Final answer format:
Confirmed (with the source file and section for each point):
- ...
Not confirmed / not found in the documents:
- ...
Sources: <file names>"""


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

@dataclass
class Step:
    n: int
    thought: str = ""
    action: dict | None = None          # {"name": ..., "arguments": ...} as chosen by the LLM
    status: str = ""                    # ok | invalid_tool | bad_arguments | tool_error | duplicate | no_evidence | final | llm_error
    observation: str = ""
    note: str = ""                      # e.g. "coerced top_k '3' -> 3"


@dataclass
class AgentResult:
    question: str
    answer: str
    stopped_because: str                # final_answer | max_steps | too_many_failures | llm_error
    steps: list[Step] = field(default_factory=list)
    evidence: list[tuple[str, str]] = field(default_factory=list)   # (source file, section)
    warnings: list[str] = field(default_factory=list)
    llm_label: str = ""

    @property
    def tool_calls_made(self) -> int:
        return sum(1 for s in self.steps if s.status == "ok")


# ---------------------------------------------------------------------------
# helpers: validation of what the LLM asked for
# ---------------------------------------------------------------------------

_HIT = re.compile(r"\[\d+\] source: (\S+) \| section: (.+?) \| distance:")


def _evidence_from(observation: str) -> list[tuple[str, str]]:
    return [(m[0], m[1]) for m in _HIT.findall(observation)]


def _parse_arguments(raw: Any) -> tuple[dict | None, str]:
    """Models sometimes send arguments as a JSON string. Accept that; reject everything else."""
    if isinstance(raw, dict):
        return raw, ""
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            return None, f"arguments are not valid JSON ({exc.msg})"
        if isinstance(value, dict):
            return value, "arguments arrived as a JSON string and were parsed"
        return None, f"arguments must be a JSON object, got {type(value).__name__}"
    return None, f"arguments must be an object, got {type(raw).__name__}"


def _coerce(args: dict, schema: dict) -> tuple[dict, list[str]]:
    """Small models often write numbers as strings ("3"). Fix only that, and say so."""
    notes, fixed = [], dict(args)
    for key, spec in schema.get("properties", {}).items():
        if key in fixed and spec.get("type") == "integer" and isinstance(fixed[key], str) \
                and re.fullmatch(r"-?\d+", fixed[key].strip()):
            notes.append(f"coerced {key} {fixed[key]!r} -> {int(fixed[key])}")
            fixed[key] = int(fixed[key])
    return fixed, notes


def _truncate(text: str) -> str:
    if len(text) <= MAX_OBSERVATION_CHARS:
        return text
    return text[:MAX_OBSERVATION_CHARS] + f"\n[... truncated, {len(text) - MAX_OBSERVATION_CHARS} more characters]"


def _check_grounding(answer: str, evidence: list[tuple[str, str]]) -> list[str]:
    """Final answer may only cite files that were actually retrieved."""
    seen = {f for f, _ in evidence}
    cited = set(re.findall(r"\b[\w-]+\.txt\b", answer))
    warnings = [f"answer cites {f}, which was never retrieved" for f in sorted(cited - seen)]
    if not cited:
        warnings.append("answer cites no source file")
    return warnings


# ---------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------

async def run_agent(
    session: ClientSession,
    llm: LLM,
    question: str,
    max_steps: int = MAX_STEPS,
    log: Callable[[str], None] = print,
) -> AgentResult:
    # Discovery (MCP tools/list). The same list is shown to the LLM and used for validation.
    mcp_tools = (await session.list_tools()).tools
    schemas = {t.name: t.input_schema for t in mcp_tools}
    llm_tools = to_ollama_format(mcp_tools)

    # Conversation + tool history. It is only ever appended to, so every decision
    # sees everything that happened before it.
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    result = AgentResult(question, "", "max_steps", llm_label=llm.label)
    executed: set[str] = set()
    failures_in_a_row = 0
    nudged_no_evidence = False

    for n in range(1, max_steps + 1):                      # <- the iteration limit
        step = Step(n)
        result.steps.append(step)

        # ---- REASON + DECIDE: the LLM chooses an action ---------------------------------
        try:
            if n == max_steps and result.evidence:
                # LAST step: withhold the tools and require an answer. Without this, a model that
                # keeps saying "I have enough" but keeps searching runs out of steps and the user
                # gets nothing, although all the evidence is already in the history.
                step.note = "last step: tools withheld, final answer required"
                reply: LLMReply = llm.chat(messages + [{"role": "user", "content": FINALISE_PROMPT}], None)
            else:
                reply = llm.chat(messages, llm_tools)
        except Exception as exc:                            # the model server can fail too
            step.status, step.note = "llm_error", f"{type(exc).__name__}: {exc}"
            failures_in_a_row += 1
            log(_fmt_step(step))
            if failures_in_a_row >= MAX_CONSECUTIVE_FAILURES:
                result.stopped_because = "llm_error"
                break
            continue

        step.thought = reply.thinking or (reply.content if reply.tool_calls else "")

        # ---- the LLM chose to answer ----------------------------------------------------
        if not reply.tool_calls:
            if not result.evidence and not nudged_no_evidence:
                # No evidence, no answer. Push back once instead of accepting a made-up answer.
                nudged_no_evidence = True
                step.status = "no_evidence"
                step.observation = "REJECTED: you answered before retrieving anything. Call a tool first."
                messages += [{"role": "assistant", "content": reply.content},
                             {"role": "user", "content": step.observation}]
                log(_fmt_step(step))
                continue
            if result.evidence and not reply.content.strip():
                # Reasoning models (e.g. qwen3.5) sometimes end a turn with everything in
                # `thinking` and an EMPTY `content`. Evidence exists, so do not give up:
                # ask again for the answer as plain text, with tools switched off.
                for attempt in range(1, MAX_FINALISE_ATTEMPTS + 1):
                    step.note = f"empty final answer; asking again in plain text (attempt {attempt})"
                    try:
                        retry = llm.chat(messages + [{"role": "user", "content": FINALISE_PROMPT}], None)
                    except Exception as exc:
                        step.note += f" - failed: {type(exc).__name__}: {exc}"
                        continue
                    if retry.content.strip():
                        reply.content = retry.content
                        break
            if not result.evidence or not reply.content.strip():
                step.status = "no_evidence" if not result.evidence else "llm_error"
                step.observation = "stopped: no usable answer"
                result.stopped_because = "too_many_failures"
                log(_fmt_step(step))
                break
            step.status = "final"
            result.answer = reply.content.strip()
            result.stopped_because = "final_answer"
            result.warnings = _check_grounding(result.answer, result.evidence)
            log(_fmt_step(step))
            break

        # ---- the LLM chose an action: ONE tool per iteration -------------------------------
        call = reply.tool_calls[0]
        if len(reply.tool_calls) > 1:
            step.note = f"model asked for {len(reply.tool_calls)} calls; only the first is run this iteration"
        step.action = {"name": call.name, "arguments": call.arguments}
        assistant_msg = {"role": "assistant", "content": reply.content,
                         "tool_calls": [{"function": {"name": call.name, "arguments": call.arguments}}]}

        # ---- VALIDATE (the application, not the LLM, owns execution) -----------------------
        observation, status = await _execute(session, call.name, call.arguments, schemas, executed, step)
        step.status, step.observation = status, observation

        if status == "ok":
            failures_in_a_row = 0
            result.evidence += [e for e in _evidence_from(observation) if e not in result.evidence]
        else:
            failures_in_a_row += 1

        # ---- OBSERVE: the result goes into the history for the next decision -------------------
        # The model also sees how many steps are left, so it can decide to stop on its own.
        hint = (f"\n\n[Step {n} of {max_steps}. If every part of the question already has evidence, "
                f"write the final answer now instead of searching again.]") if status == "ok" else ""
        messages += [assistant_msg, {"role": "tool", "tool_name": call.name, "content": observation + hint}]
        log(_fmt_step(step))

        if failures_in_a_row >= MAX_CONSECUTIVE_FAILURES:
            result.stopped_because = "too_many_failures"
            break

    if result.stopped_because != "final_answer":
        result.answer = _safe_stop_message(result, max_steps)
        log(f"\n!! stopped: {result.stopped_because}")
    return result


async def _execute(session, name, raw_args, schemas, executed, step) -> tuple[str, str]:
    """Validate the requested call, run it over MCP, return (observation, status)."""
    if name not in schemas:
        return (f"ERROR: there is no tool named {name!r}. Available tools: {', '.join(sorted(schemas))}.",
                "invalid_tool")

    args, parse_note = _parse_arguments(raw_args)
    if args is None:
        return (f"ERROR: could not use the arguments for {name}: {parse_note}. "
                f"Send a JSON object matching: {json.dumps(schemas[name].get('properties', {}))}", "bad_arguments")
    args, coerced = _coerce(args, schemas[name])
    step.note = "; ".join(x for x in [step.note, parse_note, *coerced] if x)

    problems = sorted(Draft202012Validator(schemas[name]).iter_errors(args), key=lambda e: list(e.path))
    if problems:
        detail = "; ".join(f"{'.'.join(map(str, e.path)) or 'arguments'}: {e.message}" for e in problems[:3])
        return (f"ERROR: invalid arguments for {name}: {detail}. "
                f"Required: {schemas[name].get('required', [])}.", "bad_arguments")

    key = name + json.dumps(args, sort_keys=True)
    if key in executed:
        return ("NOTE: you already made this exact call and its result is earlier in the conversation. "
                "Use that result, or change the query / arguments.", "duplicate")
    executed.add(key)

    try:                                                    # MCP tools/call
        mcp_result = await asyncio.wait_for(session.call_tool(name, args), timeout=TOOL_TIMEOUT_S)
    except asyncio.TimeoutError:
        return (f"TOOL ERROR: {name} did not answer within {TOOL_TIMEOUT_S}s.", "tool_error")
    except Exception as exc:
        return (f"TOOL ERROR: {name} failed: {type(exc).__name__}: {exc}", "tool_error")

    text = "\n".join(getattr(b, "text", "") for b in mcp_result.content).strip() or "(the tool returned nothing)"
    if mcp_result.is_error:
        return (f"TOOL ERROR: {text}", "tool_error")
    return _truncate(text), "ok"


def _safe_stop_message(result: AgentResult, max_steps: int) -> str:
    why = {
        "max_steps": f"I reached the limit of {max_steps} steps without being able to answer",
        "too_many_failures": "I kept failing to make valid tool calls",
        "llm_error": "the language model kept failing",
    }.get(result.stopped_because, "I could not finish")
    found = sorted({f"{f} ({s})" for f, s in result.evidence})
    lines = [f"I could not complete this request: {why}, and I will not guess."]
    if found:
        lines.append("Passages I did retrieve (unverified, not an answer): " + "; ".join(found) + ".")
    lines.append("Please try a narrower question.")
    return " ".join(lines)


# ---------------------------------------------------------------------------
# trace printing
# ---------------------------------------------------------------------------

def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + " ..."


def _fmt_step(s: Step) -> str:
    out = [f"\n--- Iteration {s.n} " + "-" * 56]
    if s.thought:
        out.append(f"  THOUGHT      {_clip(s.thought, 420)}")
    if s.action:
        out.append(f"  ACTION       {s.action['name']}({json.dumps(s.action['arguments'], ensure_ascii=False)})")
    if s.note:
        out.append(f"  NOTE         {s.note}")
    if s.status == "final":
        out.append("  DECISION     enough evidence -> FINAL ANSWER")
    elif s.status in ("no_evidence", "llm_error") and not s.action:
        out.append(f"  DECISION     {s.status}: {_clip(s.observation or s.note, 200)}")
    else:
        out.append(f"  STATUS       {s.status}")
        first = s.observation.splitlines()[0] if s.observation else ""
        out.append(f"  OBSERVATION  {len(s.observation)} chars; {_clip(first, 150)}")
    return "\n".join(out)