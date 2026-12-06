"""Tests for SemanticCache (LRU + similarity) and automatic provider fallback."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.core.complexity import ComplexityEstimator, load_shared_embedder
from app.core.executor import InferenceExecutor
from app.core.semantic_cache import SemanticCache
from app.models.llm_client import UnifiedLLMClient
from app.schemas import InferRequest
from app.telemetry.tracker import TelemetryTracker
from app.tools.rag_retriever import RAGRetriever


def _build_executor_with_cache(
    tmp_path: Path, handler, *, max_entries: int = 200
) -> InferenceExecutor:
    settings = Settings(
        groq_api_key="gsk_test",
        gemini_api_key="AIza_test",
        tier1_provider="groq",
        tier1_model="llama-3.1-8b-instant",
        tier2_provider="gemini",
        tier2_model="gemini-3.6-flash",
        tier3_provider="gemini",
        tier3_model="gemini-3.1-pro",
        verifier_provider="groq",
        verifier_model="llama-3.3-70b-versatile",
        sqlite_db_path=str(tmp_path / "scalability.db"),
        _env_file=None,
    )
    embedder = load_shared_embedder("all-MiniLM-L6-v2")
    estimator = ComplexityEstimator(settings=settings, embedder=embedder)
    estimator.load_or_train()
    rag = RAGRetriever(settings=settings, embedder=embedder)
    rag.load_or_build()
    tracker = TelemetryTracker(settings=settings)
    tracker.initialize()
    cache = SemanticCache(
        complexity_estimator=estimator,
        max_entries=max_entries,
        similarity_threshold=0.94,
    )
    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    llm_client = UnifiedLLMClient(settings=settings, http_client=mock_http)
    return InferenceExecutor(
        settings=settings,
        complexity_estimator=estimator,
        rag_retriever=rag,
        llm_client=llm_client,
        telemetry_tracker=tracker,
        semantic_cache=cache,
    )


@pytest.mark.asyncio
async def test_semantic_cache_hit_and_force_baseline_bypass(tmp_path: Path) -> None:
    calls = {"llm": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["llm"] += 1
        url = str(request.url)
        if "api.groq.com" in url:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": "SSH uses TCP port 22 by default."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "SSH defaults to port 22 (baseline verified)."}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 14},
            },
        )

    executor = _build_executor_with_cache(tmp_path, handler)
    try:
        # 1st call: miss -> calls Tier 1 LLM and caches verified answer
        r1 = await executor.execute(InferRequest(query="What port does SSH use by default?"))
        assert r1.metrics.total_cost_usd > 0.0
        assert calls["llm"] == 1

        # 2nd call: identical query -> hits semantic cache in < 15ms at $0.00 cost
        r2 = await executor.execute(InferRequest(query="What port does SSH use by default?"))
        assert calls["llm"] == 1  # No LLM call made
        assert r2.metrics.total_cost_usd == 0.0
        assert r2.metrics.total_latency_ms < 15.0
        assert r2.metrics.cost_savings_usd == r2.metrics.baseline_estimated_cost_usd
        node_ids = [n.id for n in r2.execution_graph.nodes]
        assert node_ids == ["input", "semantic_cache_hit", "output"]
        assert r2.execution_graph.nodes[1].kind == "semantic_cache_hit"

        # Force Baseline must bypass the semantic cache
        r3 = await executor.execute(
            InferRequest(query="What port does SSH use by default?", force_baseline=True)
        )
        assert calls["llm"] >= 2
        assert r3.metrics.total_cost_usd > 0.0
        assert not any(n.kind == "semantic_cache_hit" for n in r3.execution_graph.nodes)
    finally:
        await executor.llm_client._client.aclose()


@pytest.mark.asyncio
async def test_semantic_cache_lru_eviction(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    executor = _build_executor_with_cache(tmp_path, handler, max_entries=2)
    try:
        cache = executor.semantic_cache
        assert cache is not None
        cache.store(
            query="What is the capital of France?",
            answer="Paris",
            tier_used="tier_1_fast",
            input_tokens=10,
            output_tokens=2,
            confidence_score=0.9,
        )
        cache.store(
            query="What is the capital of Japan?",
            answer="Tokyo",
            tier_used="tier_1_fast",
            input_tokens=10,
            output_tokens=2,
            confidence_score=0.9,
        )
        # Access France so Japan becomes LRU
        assert cache.lookup("What is the capital of France?") is not None

        # Insert 3rd item -> evicts Japan
        cache.store(
            query="What is the capital of Canada?",
            answer="Ottawa",
            tier_used="tier_1_fast",
            input_tokens=10,
            output_tokens=2,
            confidence_score=0.9,
        )
        assert len(cache) == 2
        assert cache.lookup("What is the capital of France?") is not None
        assert cache.lookup("What is the capital of Canada?") is not None
        assert cache.lookup("What is the capital of Japan?") is None
    finally:
        await executor.llm_client._client.aclose()


@pytest.mark.asyncio
async def test_provider_fallback_on_429_and_timeout(tmp_path: Path) -> None:
    mode = {"case": "429"}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.groq.com" in url:
            if mode["case"] == "429":
                return httpx.Response(429, json={"error": "rate_limit_exceeded"})
            raise httpx.ReadTimeout("Simulated >12s timeout")

        # Fallback Gemini succeeds cleanly
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "Paris is the capital of France."}]}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 8},
            },
        )

    executor = _build_executor_with_cache(tmp_path, handler)
    try:
        # Case 1: Primary Groq returns 429 -> fails over to Gemini Flash Lite
        r1 = await executor.execute(
            InferRequest(query="What is the capital of France?"), use_cache=False
        )
        llm_node_1 = next(n for n in r1.execution_graph.nodes if n.id == "llm_0")
        assert llm_node_1.metadata["fallback_used"] is True
        assert llm_node_1.metadata["fallback_model"] == "gemini-3.5-flash-lite"

        # Case 2: Primary Groq times out -> fails over to Gemini Flash Lite
        mode["case"] = "timeout"
        r2 = await executor.execute(
            InferRequest(query="What is the capital of France?"), use_cache=False
        )
        llm_node_2 = next(n for n in r2.execution_graph.nodes if n.id == "llm_0")
        assert llm_node_2.metadata["fallback_used"] is True
        assert "timeout" in (llm_node_2.metadata["primary_error"] or "").lower()
    finally:
        await executor.llm_client._client.aclose()


@pytest.mark.asyncio
async def test_gemini_timeout_is_45_seconds(tmp_path: Path) -> None:
    recorded_timeouts: list[object] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_timeouts.append(request.extensions.get("timeout"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "Policy summarized cleanly."}]}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 12},
            },
        )

    executor = _build_executor_with_cache(tmp_path, handler)
    try:
        await executor.llm_client.generate_for_tier(
            "tier_2_tool",
            "Summarize the NeuroRoute threshold policy.",
        )
        assert len(recorded_timeouts) == 1
        timeout_cfg = recorded_timeouts[0]
        assert isinstance(timeout_cfg, dict)
        assert timeout_cfg.get("read") == 45.0
    finally:
        await executor.llm_client._client.aclose()
