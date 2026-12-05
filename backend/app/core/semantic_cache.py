"""In-memory LRU semantic cache reusing the shared MiniLM encoder."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import numpy as np

from app.core.complexity import ComplexityEstimator
from app.schemas import TierName


@dataclass
class CachedEntry:
    """Single cached inference response with its normalized embedding."""

    key: str
    query: str
    embedding: np.ndarray
    answer: str
    tier_used: TierName
    input_tokens: int
    output_tokens: int
    confidence_score: float


@dataclass(frozen=True)
class CacheLookupResult:
    """Result returned on a semantic cache hit."""

    entry: CachedEntry
    similarity: float
    latency_ms: float


class SemanticCache:
    """Bounded LRU semantic cache (max 200 entries) sharing ComplexityEstimator's MiniLM model."""

    def __init__(
        self,
        complexity_estimator: ComplexityEstimator,
        *,
        max_entries: int = 200,
        similarity_threshold: float = 0.94,
    ) -> None:
        self.estimator = complexity_estimator
        self.max_entries = max(1, max_entries)
        self.similarity_threshold = similarity_threshold
        self._entries: OrderedDict[str, CachedEntry] = OrderedDict()

    @staticmethod
    def _normalize_key(query: str) -> str:
        return " ".join(query.strip().lower().split())

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def lookup(self, query: str) -> Optional[CacheLookupResult]:
        """Look up a query by exact normalized match or >= 0.94 MiniLM cosine similarity."""
        if not self._entries:
            return None

        t0 = time.perf_counter()
        norm_key = self._normalize_key(query)

        # Sub-millisecond exact normalized match
        exact = self._entries.get(norm_key)
        if exact is not None:
            self._entries.move_to_end(norm_key)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return CacheLookupResult(entry=exact, similarity=1.0, latency_ms=latency_ms)

        # Semantic similarity match using the already-loaded MiniLM encoder
        q_emb = self.estimator._encode_single(query)[0]
        keys = list(self._entries.keys())
        matrix = np.stack([self._entries[k].embedding for k in keys], axis=0)
        sims = np.dot(matrix, q_emb)
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= self.similarity_threshold:
            best_key = keys[best_idx]
            self._entries.move_to_end(best_key)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return CacheLookupResult(
                entry=self._entries[best_key],
                similarity=round(best_sim, 4),
                latency_ms=latency_ms,
            )

        return None

    def store(
        self,
        *,
        query: str,
        answer: str,
        tier_used: TierName,
        input_tokens: int,
        output_tokens: int,
        confidence_score: float,
    ) -> None:
        """Store a verified response in the LRU cache, evicting the oldest entry if full."""
        norm_key = self._normalize_key(query)
        if not norm_key or not answer.strip():
            return

        q_emb = self.estimator._encode_single(query)[0]
        entry = CachedEntry(
            key=norm_key,
            query=query,
            embedding=q_emb,
            answer=answer,
            tier_used=tier_used,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            confidence_score=confidence_score,
        )

        if norm_key in self._entries:
            self._entries[norm_key] = entry
            self._entries.move_to_end(norm_key)
        else:
            if len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
            self._entries[norm_key] = entry
