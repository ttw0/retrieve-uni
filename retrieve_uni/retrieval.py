"""Small self-contained JSONL retriever used by the strict runner."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

from .environment import RetrievedDocument


class JsonlLexicalRetriever:
    """Fixed lexical retriever with the same interface as the paper's T."""

    def __init__(self, corpus_path: str | Path) -> None:
        self.documents = load_corpus(corpus_path)

    def retrieve(self, query: str, _context: Any, rewrites: Sequence[str]) -> list[RetrievedDocument]:
        query_tokens = _tokens(" ".join([query, *rewrites]))
        scored = []
        for document in self.documents:
            doc_tokens = _tokens(document.text)
            overlap = len(query_tokens & doc_tokens) / max(1, len(query_tokens))
            scored.append((overlap, document))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [document for _score, document in scored]


class DenseFaissRetriever:
    """Fixed BGE-M3 dense retriever with reciprocal-rank fusion.

    The appendix specifies normalized BGE-M3 vectors and one Top-k search per
    rewrite.  This adapter keeps the index construction local and lazy so the
    CPU smoke path does not import FAISS or sentence-transformers.
    """

    def __init__(
        self,
        corpus_path: str | Path,
        *,
        embedding_model: str = "BAAI/bge-m3",
        cache_dir: str | None = None,
        top_k: int = 20,
        normalize_embeddings: bool = True,
        rrf_k: int = 60,
    ) -> None:
        if top_k < 1 or rrf_k < 1:
            raise ValueError("top_k and rrf_k must be >= 1")
        self.documents = load_corpus(corpus_path)
        self.embedding_model = embedding_model
        self.cache_dir = cache_dir
        self.top_k = int(top_k)
        self.normalize_embeddings = bool(normalize_embeddings)
        self.rrf_k = int(rrf_k)
        self._encoder = None
        self._matrix = None
        self._faiss = None

    def _ensure_index(self) -> None:
        if self._matrix is not None:
            return
        try:
            import numpy as np
            import faiss
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "DenseFaissRetriever requires numpy, faiss, and sentence-transformers; "
                "install retrieve_uni/requirements-gpu.txt"
            ) from exc
        self._encoder = SentenceTransformer(self.embedding_model, cache_folder=self.cache_dir)
        vectors = self._encoder.encode(
            [document.text for document in self.documents],
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        self._matrix = vectors
        self._faiss = faiss.IndexFlatIP(vectors.shape[1])
        self._faiss.add(vectors)

    def retrieve(self, query: str, _context: Any, rewrites: Sequence[str]) -> list[RetrievedDocument]:
        self._ensure_index()
        queries = [str(item).strip() for item in rewrites if str(item).strip()] or [str(query)]
        ranks: dict[int, float] = {}
        for rewritten_query in queries:
            vector = self._encoder.encode(
                [rewritten_query],
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype("float32")
            _scores, indices = self._faiss.search(vector, min(self.top_k, len(self.documents)))
            for rank, index in enumerate(indices[0].tolist(), start=1):
                if index >= 0:
                    ranks[index] = ranks.get(index, 0.0) + 1.0 / (self.rrf_k + rank)
        ordered = sorted(ranks, key=lambda index: (-ranks[index], index))
        return [self.documents[index] for index in ordered]


def load_corpus(path: str | Path) -> list[RetrievedDocument]:
    import json

    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = str(row.get("doc_id", row.get("id", "")))
            text = str(row.get("text", ""))
            if not doc_id or not text:
                raise ValueError(f"corpus row missing doc_id/text at {path}:{line_number}")
            title = str(row.get("title", ""))
            rows.append(RetrievedDocument(doc_id, f"{title}\n{text}".strip(), row))
    if not rows:
        raise ValueError(f"corpus is empty: {path}")
    return rows


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text.lower())
    return set(words)
