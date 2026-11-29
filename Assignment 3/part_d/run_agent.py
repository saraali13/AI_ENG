"""
Part D - run the ReAct agent on the challenge request (or any question).

    # real model:
    PYTHONPATH=src python part_d/run_agent.py
    # offline stand-in (no Ollama; NOT a language model - shows the loop, not LLM reasoning):
    PYTHONPATH=src LLM_BACKEND=mock EMBED_BACKEND=glove python part_d/run_agent.py

    python part_d/run_agent.py --question "What time do you open on Sunday?"   # stops after 1-2 calls
    python part_d/run_agent.py --max-steps 2                                   # shows the safe stop
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.react import MAX_STEPS, run_agent
from client.llm import make_llm
from server.config import CONFIG

CHALLENGE = ("I'm planning to visit the café with my cat. Can I sit outside, what food options are "
             "available, and are there any allergy considerations I should know about?")

SERVER = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", default=CHALLENGE)
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--json-out", help="also save the full trace as JSON")
    args = ap.parse_args()

    llm = make_llm(CONFIG["llm_backend"], CONFIG["ollama_model"])
    print("=" * 78)
    print(f"LLM       : {llm.label}")
    print(f"Embedding : {os.environ.get('EMBED_BACKEND', 'e5')}   collection: {CONFIG['collection']}")
    print(f"Max steps : {args.max_steps}")
    print(f"Request   : {args.question}")
    print("=" * 78)

    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await run_agent(session, llm, args.question, max_steps=args.max_steps)

    print("\n" + "=" * 78)
    print(f"STOPPED BECAUSE : {result.stopped_because}    iterations used: {len(result.steps)}    "
          f"successful tool calls: {result.tool_calls_made}")
    print("=" * 78)
    print(result.answer)
    if result.warnings:
        print("\nGROUNDING CHECK WARNINGS:")
        for w in result.warnings:
            print(f"  - {w}")
    elif result.stopped_because == "final_answer":
        print("\nGrounding check: every cited file was retrieved during the run.")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps({
            "llm": result.llm_label, "question": result.question, "stopped_because": result.stopped_because,
            "answer": result.answer, "warnings": result.warnings,
            "steps": [s.__dict__ for s in result.steps]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
