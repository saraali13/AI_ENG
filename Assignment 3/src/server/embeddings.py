"""
Embedding backends.

Two backends sit behind one small interface (`Embedder`):

  e5     intfloat/multilingual-e5-small via sentence-transformers.
         This is what the starter project uses and the default. It needs
         to download ~470 MB from Hugging Face on first use.

  glove  GloVe 50-d word vectors, averaged per text with SIF weighting.
         A small, fully offline fallback for machines that cannot reach
         Hugging Face (for example a locked-down CI box or sandbox).
         It is a real semantic model (similar words have similar vectors)
         but a weaker one than E5. Select it with EMBED_BACKEND=glove and
         point GLOVE_PATH at glove-wiki-gigaword-50.gz
         (see scripts/fetch_glove.py).

Chroma only sees a callable that maps list[str] -> list[vector], so the rest of
the project does not care which backend is active.
"""

from __future__ import annotations

import gzip
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from chromadb import Documents, EmbeddingFunction, Embeddings

BACKEND = os.environ.get("EMBED_BACKEND", "e5").lower()
E5_MODEL = "intfloat/multilingual-e5-small"
GLOVE_PATH = Path(os.environ.get("GLOVE_PATH", Path.home() / ".cache" / "kettle" / "glove-wiki-gigaword-50.gz"))
GLOVE_VOCAB = 100_000  # the file is sorted by frequency; the head is plenty


@dataclass
class Embedder:
    """An embedding function plus the text markers the model expects."""
    function: EmbeddingFunction
    query_prefix: str
    doc_prefix: str
    name: str


# --------------------------------------------------------------------------
# GloVe backend
# --------------------------------------------------------------------------

_TOKEN = re.compile(r"[a-z]+")

# Function words carry almost no meaning for retrieval.
_STOP = set(
    "the a an to i do you is it of and my can in on because there where how what are any me we for or at be "
    "your our with that this have has from by as if so but not no yes was were will would should could may might".split()
)


class GloveEmbeddingFunction(EmbeddingFunction[Documents]):
    """Average of GloVe word vectors, down-weighting very frequent words (SIF)."""

    def __init__(self, path: str | None = None, a: float = 1e-4):
        self.path = str(path or GLOVE_PATH)
        self.a = a
        self._vectors: dict[str, np.ndarray] | None = None
        self._weights: dict[str, float] = {}
        self._common: np.ndarray | None = None  # the direction shared by all text
        self._harmonic = sum(1.0 / r for r in range(1, GLOVE_VOCAB + 1))

    # --- required by Chroma so the function can be recorded with a collection
    @staticmethod
    def name() -> str:
        return "kettle-glove-50"

    def get_config(self) -> dict:
        return {"path": self.path, "a": self.a}

    @staticmethod
    def build_from_config(config: dict) -> "GloveEmbeddingFunction":
        return GloveEmbeddingFunction(config.get("path"), config.get("a", 1e-4))

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]

    # --- loading
    def _load(self) -> None:
        if self._vectors is not None:
            return
        if not Path(self.path).exists():
            raise FileNotFoundError(
                f"GloVe file not found at {self.path}. Run scripts/fetch_glove.py "
                "or set GLOVE_PATH."
            )
        vectors: dict[str, np.ndarray] = {}
        with gzip.open(self.path, "rt", encoding="utf-8") as fh:
            next(fh)  # the file starts with a "400000 50" header line, not a word
            for rank, line in enumerate(fh, start=1):
                if rank > GLOVE_VOCAB:
                    break
                word, *nums = line.rstrip().split(" ")
                vectors[word] = np.asarray(nums, dtype=np.float32)
                # Zipf estimate of how common the word is, from its rank.
                p = 1.0 / (rank * self._harmonic)
                self._weights[word] = self.a / (self.a + p)
        self._vectors = vectors

        # Averaged word vectors share one dominant direction (the "average
        # English word"), which makes every text look alike. Remove it: take
        # the frequency-weighted mean word vector and subtract its projection.
        top = list(vectors)[:20_000]
        freq = np.array([1.0 / ((i + 1) * self._harmonic) for i in range(len(top))], dtype=np.float32)
        mean = (freq[:, None] * np.stack([vectors[w] for w in top])).sum(0)
        self._common = mean / np.linalg.norm(mean)

    def _embed_one(self, text: str) -> list[float]:
        self._load()
        assert self._vectors is not None
        acc = np.zeros(50, dtype=np.float32)
        for tok in _TOKEN.findall(text.lower()):
            vec = self._vectors.get(tok)
            if vec is not None and tok not in _STOP:
                acc += self._weights[tok] * vec
        acc = acc - float(acc @ self._common) * self._common
        norm = float(np.linalg.norm(acc))
        if norm == 0.0:
            # Nothing known in the text: return a fixed unit vector.
            acc[0] = 1.0
            norm = 1.0
        return (acc / norm).tolist()

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002 (Chroma's signature)
        return [np.asarray(self._embed_one(t), dtype=np.float32) for t in input]


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------

_cache: Embedder | None = None


def get_embedder() -> Embedder:
    """Return the configured embedder (built once per process)."""
    global _cache
    if _cache is not None:
        return _cache

    if BACKEND == "glove":
        _cache = Embedder(GloveEmbeddingFunction(), query_prefix="", doc_prefix="", name="glove-50 (SIF average)")
    elif BACKEND == "e5":
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

        _cache = Embedder(
            SentenceTransformerEmbeddingFunction(model_name=E5_MODEL),
            query_prefix="query: ",
            doc_prefix="passage: ",
            name=E5_MODEL,
        )
    else:
        raise ValueError(f"Unknown EMBED_BACKEND={BACKEND!r} (use 'e5' or 'glove')")
    return _cache
