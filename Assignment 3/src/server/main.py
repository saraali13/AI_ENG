"""
The MCP server

Offers three tools over ChromaDB, spoken over stdio as JSON-RPC 2.0:

  search          semantic search over the cafe documents (optionally filtered by file)
  list_documents  which document files exist
  get_document    one whole file, by exact name

Debug mode: RAG_DEBUG=1 prints what the server is doing to stderr.
(stdout belongs to the JSON-RPC traffic and must stay clean.)
"""

import os
import sys

os.environ["TQDM_DISABLE"] = "1"

import chromadb

# From MCP SDK v2. FastMCP of v1 is gone, replaced by MCPServer.
from mcp.server.mcpserver import MCPServer

# ToolError is the SDK's deliberate-failure exception: its message is shown to
# the model (a plain ValueError would be hidden as 'Error executing tool ...').
from mcp.server.mcpserver.exceptions import ToolError

from server.config import CONFIG
from server.embeddings import get_embedder

DEBUG = os.environ.get("RAG_DEBUG", "").lower() in ("1", "true", "yes")


def debug_log(message: str) -> None:
    if DEBUG:
        print(f"[DEBUG] {message}", file=sys.stderr)


mcp = MCPServer("rag-search-server")

EMBEDDER = get_embedder()
MAX_TOP_K = 10

_collection = None


def get_collection():
    """Return the ChromaDB collection, connecting on first use."""
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CONFIG["chroma_path"]))
        _collection = client.get_collection(
            CONFIG["collection"], embedding_function=EMBEDDER.function
        )
        debug_log(f"connected to collection '{CONFIG['collection']}' at {CONFIG['chroma_path']}")
    return _collection


def _document_names() -> list[str]:
    return sorted(p.name for p in CONFIG["documents_path"].glob("*.txt"))


@mcp.tool()
def search(query: str, top_k: int = 3, source: str | None = None) -> str:
    """
    Search the documents of a cafe called The Wandering Kettle by meaning.

    Use this to answer questions about the menu, prices, opening hours,
    location, wifi and power sockets, pets and animals, allergies and dietary
    options, the staff handbook, and the history of the shop. It returns the
    best-matching passages; if nothing relevant exists the passages will be
    unrelated, so check that they actually answer the question.

    Args:
        query: What to search for, e.g. "opening hours" or "can I bring a dog"
        top_k: How many passages to return (1-10, default 3)
        source: Optional. Only search inside this one file, e.g. "faq.txt".
                Leave empty to search every file.

    Returns:
        The passages, each with its source file, section heading and distance
        (smaller distance = closer match).
    """
    debug_log(f"search(query={query!r}, top_k={top_k}, source={source!r})")

    # Bad input raises ToolError, so MCP marks the response isError=true. Returning an
    # "Error: ..." string instead would look like a normal answer to the client.
    if not query or not query.strip():
        raise ToolError("query must be a non-empty string.")
    if not 1 <= top_k <= MAX_TOP_K:
        raise ToolError(f"top_k must be between 1 and {MAX_TOP_K}.")
    if source and source not in _document_names():
        raise ToolError(f"unknown source {source!r}. Valid sources: {', '.join(_document_names())}.")

    results = get_collection().query(
        query_texts=[EMBEDDER.query_prefix + query],
        n_results=top_k,
        where={"source": source} if source else None,
    )

    # Chroma nests one list per query around one list per hit; one query was sent.
    documents = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []
    distances = results["distances"][0] if results["distances"] else []

    if not documents:
        return "No matching passages were found."

    lines = []
    for i, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances), start=1):
        text = doc.removeprefix(EMBEDDER.doc_prefix) if EMBEDDER.doc_prefix else doc
        lines.append(
            f"[{i}] source: {meta.get('source', 'unknown')} | "
            f"section: {meta.get('section', '-')} | distance: {dist:.3f}"
        )
        lines.append(text)
        lines.append("")
    return "\n".join(lines).rstrip()


@mcp.tool()
def list_documents() -> str:
    """
    List the names of the document files that can be searched.

    Use this when the question is about what information is available,
    not about the contents of the cafe documents.

    Returns:
        The file names, one per line.
    """
    debug_log("list_documents()")
    return "\n".join(_document_names())


@mcp.tool()
def get_document(name: str) -> str:
    """
    Return one document file in full, by its exact file name.

    Use this when the file name is already known, for example from
    list_documents. To find something by meaning, use search instead.

    Args:
        name: The file name, e.g. "faq.txt"

    Returns:
        The whole text of that file.
    """
    debug_log(f"get_document(name={name!r})")

    # The model picks the name, so a wrong one is an ordinary case. Only names
    # from the listing are accepted, which also rules out path tricks.
    if name not in _document_names():
        raise ToolError(f"there is no document named {name!r}. Valid names: {', '.join(_document_names())}.")
    return (CONFIG["documents_path"] / name).read_text(encoding="utf-8")


if __name__ == "__main__":
    debug_log("MCP server starting")
    mcp.run()
