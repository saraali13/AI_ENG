"""
Settings

Read from the environment when set, otherwise fall back to a default.
Kept as one plain dictionary.
"""

import os
from pathlib import Path

# The project root, two levels above this file.
PROJECT_ROOT = Path(__file__).parent.parent.parent

CONFIG = {
    # Where the text files live
    "documents_path": Path(os.environ.get(
        "RAG_DOCUMENTS_PATH",
        PROJECT_ROOT / "data" / "documents"
    )),

    # Where ChromaDB keeps its data
    "chroma_path": Path(os.environ.get(
        "RAG_CHROMA_PATH",
        PROJECT_ROOT / "chroma_db"
    )),

    # Which collection the MCP server searches.
    #   documents          baseline: one whole file per entry (the starter's design)
    #   documents_chunked  improved: one section per entry, with metadata
    "collection": os.environ.get("RAG_COLLECTION", "documents_chunked"),

    # Which model Ollama should run
    "ollama_model": os.environ.get("OLLAMA_MODEL", "qwen3.5:4b"),

    # LLM backend for the client / agent: "ollama" (real) or "mock" (offline stand-in)
    "llm_backend": os.environ.get("LLM_BACKEND", "ollama"),

    # Embedding backend is chosen in server/embeddings.py (EMBED_BACKEND=e5|glove).
}
