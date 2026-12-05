"""Local FAISS vector search retriever over technical knowledge base documents."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import Settings, get_settings
from app.core.complexity import load_shared_embedder


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved knowledge-base chunk with cosine similarity score."""

    chunk_id: str
    source: str
    text: str
    score: float


@dataclass(frozen=True)
class RAGResult:
    """Result bundle from FAISS vector retrieval."""

    chunks: List[RetrievedChunk]
    latency_ms: float


def _chunk_text(text: str, max_chars: int = 500, overlap: int = 80) -> list[str]:
    """Split markdown/text into overlapping semantic chunks."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}".strip() if current else para
        else:
            if current:
                chunks.append(current)
            if len(para) <= max_chars:
                # Seed next chunk with tail overlap from previous chunk if available
                tail = current[-overlap:] if current and overlap > 0 else ""
                current = f"{tail}\n{para}".strip() if tail else para
            else:
                # Split oversized paragraph cleanly
                start = 0
                while start < len(para):
                    end = min(len(para), start + max_chars)
                    chunks.append(para[start:end].strip())
                    if end >= len(para):
                        break
                    start = max(start + 1, end - overlap)
                current = ""

    if current:
        chunks.append(current)
    return chunks


class RAGRetriever:
    """FAISS IndexFlatIP retriever backed by all-MiniLM-L6-v2 embeddings."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedder: Optional[SentenceTransformer] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder
        self.index: Optional[faiss.Index] = None
        self.chunks: list[dict[str, str]] = []
        self.is_ready: bool = False

    def _compute_kb_manifest(self, kb_dir: Path) -> list[dict[str, int | str]]:
        """Return deterministic file metadata snapshot for knowledge_base/ freshness checks."""
        if not kb_dir.exists():
            return []
        entries: list[dict[str, int | str]] = []
        for doc_path in sorted(
            p for p in kb_dir.iterdir() if p.is_file() and p.suffix.lower() in (".md", ".txt")
        ):
            stat = doc_path.stat()
            entries.append(
                {
                    "name": doc_path.name,
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            )
        return entries

    def load_or_build(self, force_rebuild: bool = False) -> None:
        """Load persisted FAISS index if up-to-date with knowledge_base/, else rebuild."""
        if self.embedder is None:
            self.embedder = load_shared_embedder("all-MiniLM-L6-v2")

        kb_dir = self.settings.resolve_path(self.settings.knowledge_base_dir)
        index_dir = self.settings.resolve_path(self.settings.faiss_index_dir)
        index_file = index_dir / "index.faiss"
        meta_file = index_dir / "chunks.json"
        manifest_file = index_dir / "manifest.json"
        current_manifest = self._compute_kb_manifest(kb_dir)

        manifest_matches = False
        if manifest_file.exists():
            try:
                saved_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                manifest_matches = saved_manifest == current_manifest
            except Exception:
                manifest_matches = False

        if (
            index_file.exists()
            and meta_file.exists()
            and manifest_matches
            and not force_rebuild
        ):
            self.index = faiss.read_index(str(index_file))
            self.chunks = json.loads(meta_file.read_text(encoding="utf-8"))
            self.is_ready = self.index.ntotal > 0
            return

        self._build_from_directory(kb_dir, index_dir, current_manifest)

    def _build_from_directory(
        self,
        kb_dir: Path,
        index_dir: Path,
        manifest: Optional[list[dict[str, int | str]]] = None,
    ) -> None:
        if not kb_dir.exists():
            raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

        doc_files = sorted(
            p for p in kb_dir.iterdir() if p.is_file() and p.suffix.lower() in (".md", ".txt")
        )
        if not doc_files:
            raise FileNotFoundError(f"No .md or .txt files found in {kb_dir}")

        all_chunks: list[dict[str, str]] = []
        for doc_path in doc_files:
            content = doc_path.read_text(encoding="utf-8")
            for idx, chunk_str in enumerate(_chunk_text(content)):
                all_chunks.append(
                    {
                        "chunk_id": f"{doc_path.stem}#{idx}",
                        "source": doc_path.name,
                        "text": chunk_str,
                    }
                )

        assert self.embedder is not None
        texts = [c["text"] for c in all_chunks]
        embeddings = self.embedder.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(index_dir / "index.faiss"))
        (index_dir / "chunks.json").write_text(
            json.dumps(all_chunks, indent=2), encoding="utf-8"
        )
        effective_manifest = (
            manifest if manifest is not None else self._compute_kb_manifest(kb_dir)
        )
        (index_dir / "manifest.json").write_text(
            json.dumps(effective_manifest, indent=2), encoding="utf-8"
        )

        self.index = index
        self.chunks = all_chunks
        self.is_ready = index.ntotal > 0

    def retrieve(
        self, query: str, *, top_k: int = 4, min_score: float = 0.20
    ) -> RAGResult:
        """Retrieve top-k semantically similar knowledge-base chunks for query."""
        if not self.is_ready or self.index is None or self.embedder is None:
            raise RuntimeError("RAGRetriever is not initialized. Call load_or_build() first.")

        t0 = time.perf_counter()
        q_emb = self.embedder.encode(
            [query],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q_emb, k)

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            if float(score) < min_score:
                continue
            item = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=item["chunk_id"],
                    source=item["source"],
                    text=item["text"],
                    score=round(float(score), 4),
                )
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RAGResult(chunks=results, latency_ms=latency_ms)
