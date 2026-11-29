"""
The indexer

Reads the text files and stores them in ChromaDB. It builds TWO collections so
the effect of chunking can be measured (Part A, improvement):

  documents          baseline  - one entry per file (as in the starter project)
  documents_chunked  improved  - one entry per section, with metadata
                                 (source file, section heading, position)

Run:  python -m server.indexer
"""

from __future__ import annotations

import os

os.environ["TQDM_DISABLE"] = "1"

from pathlib import Path

import chromadb

from server.config import CONFIG
from server.embeddings import get_embedder


def load_text_files(documents_path: Path) -> list[dict]:
    """Read every .txt file in the folder (sorted, so runs are reproducible)."""
    files = []
    for txt_file in sorted(documents_path.glob("*.txt")):
        content = txt_file.read_text(encoding="utf-8")
        files.append({"filename": txt_file.name, "content": content})
    return files


def _is_heading(paragraph: str) -> bool:
    """Section headings in these files are a single ALL-CAPS line."""
    p = paragraph.strip()
    return bool(p) and "\n" not in p and p.upper() == p and any(c.isalpha() for c in p)


def chunk_document(filename: str, content: str) -> list[dict]:
    """
    Split one file into sections.

    The file's first line is its title. Every ALL-CAPS line starts a new
    section, which runs until the next heading. Each chunk repeats the title
    and heading in its text so it still makes sense on its own, and carries
    the same information as metadata so it can be filtered and cited.
    """
    paragraphs = [p.strip() for p in content.strip().split("\n\n") if p.strip()]
    title = paragraphs[0].splitlines()[0].strip()

    sections: list[tuple[str, list[str]]] = []
    # Anything between the title and the first heading is kept as an intro.
    current_heading, current_body = "INTRODUCTION", []
    for paragraph in paragraphs[1:] if len(paragraphs[0].splitlines()) == 1 else paragraphs:
        if _is_heading(paragraph):
            if current_body:
                sections.append((current_heading, current_body))
            current_heading, current_body = paragraph.strip(), []
        else:
            current_body.append(paragraph)
    if current_body:
        sections.append((current_heading, current_body))

    chunks = []
    for index, (heading, body) in enumerate(sections):
        text = f"{title}. {heading}.\n" + "\n\n".join(body)
        chunks.append({
            "id": f"{filename}#{index}",
            "text": text,
            "metadata": {
                "source": filename,
                "section": heading,
                "chunk_index": index,
                "doc_title": title,
            },
        })
    return chunks


def _open_client(chroma_path: Path):
    return chromadb.PersistentClient(path=str(chroma_path))


def _fresh_collection(client, name: str, embedder):
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    # Cosine distance, so "1 - cosine similarity" holds exactly.
    return client.create_collection(
        name=name,
        embedding_function=embedder.function,
        configuration={"hnsw": {"space": "cosine"}},
    )


def index_documents(documents_path: Path, chroma_path: Path) -> dict[str, int]:
    """Build both collections. Returns {collection_name: entries_stored}."""
    embedder = get_embedder()
    print("=== Indexing ===")
    print(f"Documents : {documents_path}")
    print(f"ChromaDB  : {chroma_path}")
    print(f"Embedding : {embedder.name}")

    files = load_text_files(documents_path)
    print(f"\n[1] Read {len(files)} files")
    if not files:
        print("Warning: no .txt files found")
        return {}

    client = _open_client(chroma_path)

    # --- baseline: one entry per file -------------------------------------
    base = _fresh_collection(client, "documents", embedder)
    base.add(
        ids=[f["filename"] for f in files],
        documents=[embedder.doc_prefix + f["content"] for f in files],
        metadatas=[{"source": f["filename"], "section": "(whole file)"} for f in files],
    )
    print(f"[2] 'documents'         : {base.count()} entries (one per file)")

    # --- improved: one entry per section ----------------------------------
    chunks = [c for f in files for c in chunk_document(f["filename"], f["content"])]
    improved = _fresh_collection(client, "documents_chunked", embedder)
    improved.add(
        ids=[c["id"] for c in chunks],
        documents=[embedder.doc_prefix + c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    print(f"[3] 'documents_chunked' : {improved.count()} entries (one per section)")
    return {"documents": base.count(), "documents_chunked": improved.count()}


def main() -> None:
    index_documents(CONFIG["documents_path"], CONFIG["chroma_path"])


if __name__ == "__main__":
    main()
