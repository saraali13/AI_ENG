"""
The LLM layer (Parts C and D).

One tiny interface, three implementations:

  OllamaLLM        the real thing: a local model served by Ollama (qwen3.5:4b by default).
                   This is what the assignment is about.

  ScriptedLLM      replays a fixed list of replies. Used by the unit tests to make
                   the agent loop meet bad behaviour (unknown tool, malformed
                   arguments, endless calling) on purpose and deterministically.

  OfflineDemoLLM   a rule-based stand-in so the whole pipeline can be run on a
                   machine with no Ollama (e.g. a sandbox). IT IS NOT A LANGUAGE
                   MODEL. It follows a hand-written policy, so a trace made with it
                   shows the LOOP working, not an LLM reasoning. Every trace file
                   records which implementation produced it.

The agent only ever calls `llm.chat(messages, tools)`, so swapping is one flag.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    name: str
    arguments: Any            # normally a dict; may be a str or junk when a model misbehaves


@dataclass
class LLMReply:
    content: str = ""                         # the text the model wrote
    tool_calls: list[ToolCall] = field(default_factory=list)
    thinking: str = ""                        # the model's reasoning, when it exposes one


class LLM(Protocol):
    label: str

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply: ...


# ---------------------------------------------------------------------------
# 1. Ollama (real)
# ---------------------------------------------------------------------------

class OllamaLLM:
    def __init__(self, model: str, think: bool = True):
        import ollama  # imported here so the other backends work without it
        self._ollama = ollama
        self.model = model
        self.think = think
        self.label = f"ollama:{model}"

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        # Thinking helps small models choose tools; it is also the "Thought" in ReAct.
        kwargs["think"] = self.think if tools else False
        response = self._ollama.chat(**kwargs)
        msg = response.message
        calls = [
            ToolCall(tc.function.name, dict(tc.function.arguments or {}))
            for tc in (msg.tool_calls or [])
        ]
        return LLMReply(content=(msg.content or "").strip(), tool_calls=calls,
                        thinking=(getattr(msg, "thinking", None) or "").strip())


# ---------------------------------------------------------------------------
# 2. Scripted (tests)
# ---------------------------------------------------------------------------

class ScriptedLLM:
    """Returns the given replies in order; repeats the last one when it runs out."""

    def __init__(self, replies: list[LLMReply]):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []   # the messages it was shown, for assertions
        self.label = "scripted (test double)"

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        self.calls.append([dict(m) for m in messages])
        index = min(len(self.calls) - 1, len(self.replies) - 1)
        return self.replies[index]


# ---------------------------------------------------------------------------
# 3. Offline demo stand-in (NOT a language model)
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[a-z]+")
_STOP = set("the a an to i do you is it of and my can in on there where how what are any me we for or at be your "
            "with that this have has from by as if so but not no yes was were will would should could may might "
            "cafe visit visiting planning".split())

# Question-keyword -> (topic name, search query the stand-in would issue)
_TOPICS = [
    (("outside", "outdoor", "terrace", "sit", "seat", "seating"), "outdoor",
     "outdoor terrace seating animals pets"),
    (("food", "eat", "menu", "hungry", "lunch", "breakfast"), "food",
     "food menu plates sandwiches pastries"),
    (("allergy", "allergies", "allergic", "allergen", "vegan", "dairy", "gluten", "nut", "nuts"), "allergy",
     "allergy dairy wheat nuts eggs dietary notes"),
]
_ANIMALS = ("cat", "dog", "puppy", "kitten", "pet")


def _tool_observations(messages: list[dict]) -> list[str]:
    return [m["content"] for m in messages if m.get("role") == "tool"]


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


class OfflineDemoLLM:
    """
    A hand-written policy that behaves like a tool-using model, deterministically.

    Decision rule (this is the whole 'intelligence'):
      1. For each topic the question mentions that has not been searched yet, search it.
      2. If the question names an animal and NO observation mentions it, run one
         targeted follow-up search (this call depends on what came back earlier).
      3. Otherwise write a final answer assembled from the observations.
    For single-question RAG (no 'tools' given) it writes an extractive answer.
    """

    def __init__(self, max_distance: float | None = None):
        self.label = "offline-demo stand-in (rule-based, NOT a language model)"
        self.max_distance = max_distance

    # -- public --------------------------------------------------------------
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        question = next(m["content"] for m in messages if m["role"] == "user")
        if any("relevance judge" in m["content"] for m in messages if m["role"] == "system"):
            return LLMReply(content="YES")     # no judgement offline: the check is a no-op here
        if not tools:                                  # plain answer-writing call (Part C step 2)
            return LLMReply(content=self._extractive_answer(messages))
        if self._is_single_shot(messages):             # Part C: first call -> just search the question
            if not _tool_observations(messages):
                return self._call("search", {"query": question, "top_k": 3},
                                  "The question needs facts from the cafe documents, so I will search.")
            return LLMReply(content=self._extractive_answer(messages))
        return self._react_step(question, messages)

    # -- ReAct policy --------------------------------------------------------
    @staticmethod
    def _is_single_shot(messages: list[dict]) -> bool:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        return "ReAct" not in system

    def _react_step(self, question: str, messages: list[dict]) -> LLMReply:
        q = question.lower()
        used = {tc["function"]["name"] + json.dumps(tc["function"]["arguments"], sort_keys=True)
                for m in messages for tc in m.get("tool_calls", [])}
        obs = _tool_observations(messages)
        done_queries = " ".join(used)

        for keywords, topic, query in _TOPICS:
            if any(k in _words(q) or k in q for k in keywords) and query not in done_queries:
                missing = [t for _, t, qq in _TOPICS if qq not in done_queries and any(k in q for k in _TOPICS_KW[t])]
                return self._call(
                    "search", {"query": query, "top_k": 3},
                    f"Still missing evidence about '{topic}'. Topics not yet researched: {missing}. "
                    f"I will search for it.")

        if not obs and not _topics_in(q):
            return self._call("search", {"query": question, "top_k": 3},
                              "No special topic recognised; the question needs facts, so I will search it directly.")

        animal = next((a for a in _ANIMALS if re.search(rf"\b{a}s?\b", q)), None)
        if animal and not any(re.search(rf"\b{animal}s?\b", o.lower()) for o in obs):
            follow = {"name": "search", "args": {"query": f"{animal} allowed", "top_k": 2, "source": "faq.txt"}}
            if json.dumps(follow["args"], sort_keys=True) not in done_queries:
                return self._call(
                    "search", follow["args"],
                    f"The results so far talk about animals but never mention a {animal}. Before saying anything "
                    f"about {animal}s I should check the FAQ directly.")

        return LLMReply(
            thinking=("Every topic in the question has evidence now"
                      + (f", and I checked the {animal} wording" if animal else "")
                      + ". I can answer and must separate what is confirmed from what is not."),
            content=self._compose_final(question, obs, animal))

    @staticmethod
    def _call(name: str, args: dict, thought: str) -> LLMReply:
        return LLMReply(thinking=thought, tool_calls=[ToolCall(name, args)])

    # -- answer writing ------------------------------------------------------
    @staticmethod
    def _passages(text: str) -> list[dict]:
        out = []
        for block in re.split(r"\n(?=\[\d+\] source:)", text.strip()):
            m = re.match(r"\[\d+\] source: (\S+) \| section: (.+?) \| distance: ([\d.]+)\n(.*)", block, re.S)
            if m:
                out.append({"source": m[1], "section": m[2], "distance": float(m[3]), "text": m[4].strip()})
        return out

    def _extractive_answer(self, messages: list[dict]) -> str:
        """Pick the sentences of the retrieved text that best overlap the question."""
        prompt = messages[-1]["content"]
        question = (re.search(r"\[Question\]\n(.*?)\n", prompt, re.S) or re.search(r"(.+)", prompt)).group(1)
        if "NO_RELEVANT_CONTEXT" in prompt:
            return "I don't have that information in the cafe documents."
        qw = _words(question)
        best = []
        reference = prompt.split("[Reference]", 1)[-1].split("[Question]", 1)[0]   # passages only
        for p in self._passages(reference):
            for sent in re.split(r"(?<=[.!?])\s+|\n", p["text"]):
                score = len(qw & _words(sent))
                if score and "Wandering Kettle -" not in sent:
                    best.append((score, sent.strip(), p["source"]))
        best.sort(key=lambda x: -x[0])
        if not best:
            return "I don't have that information in the cafe documents."
        top = best[:3]
        return " ".join(s for _, s, _ in top) + "  (Sources: " + ", ".join(sorted({f for _, _, f in top})) + ")"

    def _compose_final(self, question: str, obs: list[str], animal: str | None) -> str:
        passages = [p for o in obs for p in self._passages(o)]
        by = lambda f, s=None: [p for p in passages if p["source"] == f and (s is None or p["section"] == s)]
        lines, sources, missing = [], set(), []
        q = question.lower()

        if "outdoor" in _topics_in(q):
            animals = by("faq.txt", "ANIMALS")
            if animals:
                lines.append("CONFIRMED - Outdoor seating: dogs are welcome on the small terrace at the top of the "
                             "stairs, not inside; assistance animals are welcome anywhere (faq.txt, ANIMALS).")
                sources.add("faq.txt")
            if animal and not any(re.search(rf"\b{animal}s?\b", p["text"].lower()) for p in passages):
                missing.append(f"Whether a {animal} is allowed - the documents mention dogs and assistance animals "
                               f"only, and never {animal}s.")
        if "food" in _topics_in(q):
            food = by("menu_food.txt")
            if food:
                items = re.findall(r"^([A-Z][^\n$]+?) - \$([\d.]+)", food[0]["text"], re.M)[:4]
                lines.append(f"CONFIRMED - Food: {food[0]['section'].lower()} (e.g. " +
                             "; ".join(f"{n.strip()} ${p}" for n, p in items) +
                             ") - see the full food menu (menu_food.txt).")
                sources.add("menu_food.txt")
        if "allergy" in _topics_in(q):
            al = by("allergens.txt")
            if al:
                lines.append("CONFIRMED - Allergies: tell the register before ordering; the kitchen is small and "
                             "traces cannot be ruled out; no peanuts are used; oat and soy milk are available "
                             "(allergens.txt).")
                sources.add("allergens.txt")
        if not lines and passages:
            qw = _words(question)
            scored = sorted(((len(qw & _words(sent)), sent.strip(), p["source"], p["section"])
                             for p in passages for sent in re.split(r"(?<=[.!?])\s+|\n", p["text"])
                             if "Wandering Kettle -" not in sent), key=lambda x: -x[0])
            top = [t for t in scored[:2] if t[0] > 0]
            if top:
                out = ["Confirmed by the documents:"] + [f"- {t[1]} ({t[2]}, {t[3]})" for t in top]
                return "\n".join(out + ["", "Sources: " + ", ".join(sorted({t[2] for t in top}))])
        if not lines:
            return "I could not find this in the cafe documents."
        out = ["Confirmed by the documents:"] + [f"- {l.split(' - ', 1)[1]}" for l in lines]
        if missing:
            out += ["", "Not confirmed (do not assume):"] + [f"- {m}" for m in missing]
        out += ["", "Sources: " + ", ".join(sorted(sources))]
        return "\n".join(out)


_TOPICS_KW = {t: kws for kws, t, _ in _TOPICS}


def _topics_in(q: str) -> list[str]:
    return [t for kws, t, _ in _TOPICS if any(k in q for k in kws)]


# ---------------------------------------------------------------------------
# factory
# ---------------------------------------------------------------------------

def make_llm(backend: str, model: str) -> LLM:
    if backend == "ollama":
        return OllamaLLM(model)
    if backend == "mock":
        return OfflineDemoLLM()
    raise ValueError(f"unknown LLM backend {backend!r} (use 'ollama' or 'mock')")
