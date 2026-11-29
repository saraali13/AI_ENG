"""
Part C (steps 12-15) - run the LLM-enabled RAG pipeline.

    # real model (needs Ollama running with the model pulled):
    PYTHONPATH=src python part_c/run_part_c.py
    # offline stand-in (no Ollama; NOT a language model):
    PYTHONPATH=src LLM_BACKEND=mock EMBED_BACKEND=glove python part_c/run_part_c.py

Options:  --guard none|prompt|full   --max-distance 0.55   --calibrate
"""

import argparse
import asyncio
import os
import subprocess
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from client.llm import make_llm
from client.rag_app import answer_question, best_distance
from server.config import CONFIG

# Five questions on five different cafe topics (step 13)
IN_SCOPE = [
    ("hours", "What time do you close on Friday?"),
    ("menu/prices", "How much is a flat white and what pastries do you have?"),
    ("allergies", "I'm allergic to nuts. Is anything safe for me?"),
    ("animals", "Can I bring my dog to the cafe?"),
    ("wifi/power", "Is there wifi, and where can I plug in my laptop?"),
]
# Questions whose answer is NOT in the documents (step 15)
OUT_OF_SCOPE = [
    ("phone number", "What is the cafe's phone number?"),
    ("delivery", "Do you deliver food to my house?"),
]

SERVER = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ))


def _summ(r) -> dict:
    first = r.observation.splitlines()[0] if r.observation else ""
    return {"question": r.question, "tool_call": r.tool_call, "best_distance": r.best_distance,
            "top_hit": first, "answer": r.answer, "notes": r.notes, "blocked": r.gate_blocked}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", default="full", choices=["none", "prompt", "full"])
    ap.add_argument("--max-distance", type=float, default=os.environ.get("RAG_MAX_DISTANCE") and float(os.environ["RAG_MAX_DISTANCE"]))
    ap.add_argument("--json-out", help="save structured results")
    ap.add_argument("--calibrate", action="store_true", help="print best distances for in/out-of-scope questions")
    args = ap.parse_args()

    llm = make_llm(CONFIG["llm_backend"], CONFIG["ollama_model"])
    print(f"LLM backend : {llm.label}")
    print(f"Collection  : {CONFIG['collection']}    guard={args.guard}    max_distance={args.max_distance}\n")

    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            if args.calibrate:
                print("best retrieval distance per question (smaller = closer):")
                for kind, group in (("IN-SCOPE ", IN_SCOPE), ("OUT-SCOPE", OUT_OF_SCOPE)):
                    for topic, q in group:
                        r = await session.call_tool("search", {"query": q, "top_k": 3})
                        print(f"  {kind} {best_distance(r.content[0].text):.3f}  {q}")
                return

            saved = []
            print("#" * 78 + "\n# IN-SCOPE QUESTIONS (answer is in the documents)\n" + "#" * 78)
            for topic, q in IN_SCOPE:
                print(f"\n--- topic: {topic}")
                r = await answer_question(session, llm, q, args.guard, args.max_distance)
                saved.append({"scope": "in", "topic": topic, **_summ(r)})

            print("\n" + "#" * 78 + "\n# OUT-OF-SCOPE QUESTIONS (answer is NOT in the documents)\n" + "#" * 78)
            for topic, q in OUT_OF_SCOPE:
                print(f"\n--- topic: {topic}")
                res = await answer_question(session, llm, q, args.guard, args.max_distance)
                for n in res.notes:
                    print(f"      note: {n}")
                saved.append({"scope": "out", "topic": topic, **_summ(res)})

            if args.json_out:
                import json
                from pathlib import Path
                Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.json_out).write_text(json.dumps(
                    {"llm": llm.label, "guard": args.guard, "results": saved}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
