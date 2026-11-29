# Wandering Kettle Knowledge Assistant (Assignment 3)

Evidence status - read first. 
This copy of the evidence was produced in an offline sandbox that could not reach Hugging Face or Ollama. Retrieval therefore used GloVe-50 averaged embeddings instead of multilingual-e5-small, and the "LLM" in Parts C and D is a rule-based stand-in, not a language model. The MCP server, JSON-RPC traffic, tools, agent loop, safeguards and tests are the real code. 
To replace this evidence: ollama pull qwen3.5:4b, run ./run_all.sh, then node report/build_report.js; re-check the interpretive sentences against the new numbers.

Parts: `part_a/` retrieval evaluation, `part_b/` raw JSON-RPC + SDK clients, `part_c/` LLM+RAG, `part_d/` ReAct agent.
Code: `src/server` (MCP server, indexer, embeddings), `src/client` (LLM layer, RAG pipeline), `src/agent/react.py` (the loop).

Setup: `pip install -e . jsonschema ollama pytest pytest-asyncio` (Python 3.12+), `ollama pull qwen3.5:4b`.
Run: `python -m server.indexer`, then each part script (see DEMO_SCRIPT.md). `pytest` runs 30 tests with no Ollama.
Evidence: `./run_all.sh` writes `outputs/`; `node report/build_report.js` builds `report/Report.docx`.

Offline mode (no Hugging Face/Ollama): `EMBED_BACKEND=glove LLM_BACKEND=mock` uses GloVe vectors
(`python scripts/fetch_glove.py`) and a rule-based stand-in that is NOT a language model.
The committed outputs/ and report were produced in this offline mode; re-run with the real models before submitting.
