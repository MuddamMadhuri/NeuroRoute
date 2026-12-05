"""Phase 3 verification tests: /v1/infer, confidence checks, automatic escalation, and telemetry."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.complexity import ComplexityEstimator, load_shared_embedder
from app.core.executor import InferenceExecutor
from app.main import create_app
from app.models.llm_client import UnifiedLLMClient
from app.schemas import InferRequest
from app.telemetry.tracker import TelemetryTracker
from app.tools.rag_retriever import RAGRetriever


def _build_mock_executor(tmp_path: Path, handler) -> InferenceExecutor:
    settings = Settings(
        groq_api_key="gsk_test",
        gemini_api_key="AIza_test",
        sqlite_db_path=str(tmp_path / "telemetry.db"),
        _env_file=None,
    )
    embedder = load_shared_embedder("all-MiniLM-L6-v2")
    estimator = ComplexityEstimator(settings=settings, embedder=embedder)
    estimator.load_or_train()
    rag = RAGRetriever(settings=settings, embedder=embedder)
    rag.load_or_build()
    tracker = TelemetryTracker(settings=settings)
    tracker.initialize()
    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    llm_client = UnifiedLLMClient(settings=settings, http_client=mock_http)
    return InferenceExecutor(
        settings=settings,
        complexity_estimator=estimator,
        rag_retriever=rag,
        llm_client=llm_client,
        telemetry_tracker=tracker,
    )


@pytest.mark.asyncio
async def test_easy_query_fast_path(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "Paris is the capital of France."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 18, "completion_tokens": 8},
            },
        )

    executor = _build_mock_executor(tmp_path, handler)
    try:
        res = await executor.execute(InferRequest(query="What is the capital of France?"))
        assert res.routing_decision.initial_tier == "tier_1_fast"
        assert res.routing_decision.final_tier == "tier_1_fast"
        assert res.metrics.escalated is False
        assert res.metrics.confidence_score >= 0.78
        assert res.metrics.cost_savings_usd > 0.0
        node_kinds = {n.kind for n in res.execution_graph.nodes}
        assert "llm_tier_1" in node_kinds
        assert "tool_rag" not in node_kinds
        assert "tool_math" not in node_kinds
    finally:
        await executor.llm_client._client.aclose()


@pytest.mark.asyncio
async def test_math_and_rag_tool_execution(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        "Per the NeuroRoute architecture docs, the default confidence "
                                        "threshold is 0.78, and 12500 * (1 + 0.065)**8 equals 20687.44553."
                                    )
                                }
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 140, "candidatesTokenCount": 32},
            },
        )

    executor = _build_mock_executor(tmp_path, handler)
    try:
        res = await executor.execute(
            InferRequest(
                query="According to the NeuroRoute architecture docs, calculate 12500 * (1 + 0.065)**8."
            )
        )
        assert res.routing_decision.initial_tier == "tier_2_tool"
        assert res.routing_decision.requires_rag is True
        assert res.routing_decision.requires_math_tool is True
        assert res.metrics.escalated is False
        assert res.metrics.confidence_score >= 0.90
        node_map = {n.id: n for n in res.execution_graph.nodes}
        assert node_map["rag_retriever"].status == "completed"
        assert node_map["math_sandbox"].status == "completed"
        assert node_map["math_sandbox"].metadata["result"] is not None
    finally:
        await executor.llm_client._client.aclose()


@pytest.mark.asyncio
async def test_forced_escalation_chain_and_telemetry(tmp_path: Path) -> None:
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        url = str(request.url)

        # 1st call: Tier 1 (Groq) returns uncertain answer -> triggers escalation to Tier 2
        if call_count["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "I am not sure and cannot verify this without more context."
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 12},
                },
            )

        # 2nd call: Tier 2 (Gemini) returns an off-topic short answer with low QA similarity -> escalates to Tier 3
        if call_count["n"] == 2:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {"content": {"parts": [{"text": "Bananas are yellow."}]} , "finishReason": "STOP"}
                    ],
                    "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 5},
                },
            )

        # 3rd call: Tier 3 (Gemini Pro) returns rigorous answer
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": (
                                            "The capital of France is Paris, which sits along the Seine River."
                                        )
                                    }
                                ]
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 18},
                },
            )

        # 4th call: Cross-model Verifier (Groq) approves Tier 3 output
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "score": 0.96,
                                    "verdict": "pass",
                                    "reason": "Direct, accurate, verified answer",
                                }
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 60, "completion_tokens": 20},
            },
        )

    executor = _build_mock_executor(tmp_path, handler)
    try:
        res = await executor.execute(
            InferRequest(query="What is the capital of France?", confidence_threshold=0.78)
        )
        assert res.routing_decision.initial_tier == "tier_1_fast"
        assert res.routing_decision.final_tier == "tier_3_deep"
        assert res.metrics.escalated is True
        assert res.metrics.escalation_count == 2
        assert len(res.metrics.escalation_reasons) == 2
        assert res.metrics.confidence_score >= 0.90
        assert any(e.escalated for e in res.execution_graph.edges)
        assert any(n.kind == "verifier" and n.status == "completed" for n in res.execution_graph.nodes)

        summary = executor.telemetry_tracker.get_summary()
        assert summary.total_requests == 1
        assert summary.escalation_rate_pct == 100.0
        assert summary.tier_distribution["tier_3_deep"] == 1
    finally:
        await executor.llm_client._client.aclose()


def test_http_infer_and_telemetry_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test")
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "http_telemetry.db"))
    monkeypatch.setenv("TIER1_MODEL", "llama-3.1-8b-instant")
    monkeypatch.setenv("TIER2_MODEL", "gemini-3.6-flash")
    monkeypatch.setenv("TIER3_MODEL", "gemini-3.1-pro")
    monkeypatch.setenv("VERIFIER_MODEL", "llama-3.3-70b-versatile")

    from app.config import get_settings

    get_settings.cache_clear()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "Ottawa is the capital of Canada."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 16, "completion_tokens": 7},
            },
        )

    app = create_app()
    with TestClient(app) as client:
        # Swap the transport of the app's UnifiedLLMClient for deterministic HTTP test
        app.state.llm_client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        )
        resp = client.post("/v1/infer", json={"query": "What is the capital of Canada?"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == "Ottawa is the capital of Canada."
        assert data["routing_decision"]["initial_tier"] == "tier_1_fast"

        summary_resp = client.get("/v1/telemetry/summary")
        assert summary_resp.status_code == 200
        summary = summary_resp.json()
        assert summary["total_requests"] == 1
        assert summary["tier_distribution"]["tier_1_fast"] == 1

    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_multimodal_raw_base64_and_mime_type(tmp_path: Path) -> None:
    import base64

    captured_gemini_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "generativelanguage.googleapis.com" in str(request.url):
            body = json.loads(request.content.decode("utf-8"))
            captured_gemini_bodies.append(body)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "The attached image shows a green status indicator."}
                                ]
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 310, "candidatesTokenCount": 12},
                },
            )
        return httpx.Response(404, json={"error": "unexpected"})

    executor = _build_mock_executor(tmp_path, handler)
    try:
        raw_b64 = base64.b64encode(b"\xff\xd8\xff\xe0fake-jpeg-payload").decode("ascii")
        res = await executor.execute(
            InferRequest(
                query="Describe what is shown in this attached image.",
                image_base64=raw_b64,
                image_mime_type="image/jpeg",
            )
        )
        assert res.routing_decision.requires_vision is True
        assert res.routing_decision.initial_tier == "tier_2_tool"
        assert len(captured_gemini_bodies) == 1
        parts = captured_gemini_bodies[0]["contents"][0]["parts"]
        assert any(
            p.get("inline_data") == {"mime_type": "image/jpeg", "data": raw_b64}
            for p in parts
        )
    finally:
        await executor.llm_client._client.aclose()


@pytest.mark.asyncio
async def test_novacloud_policy_rag_and_refusal_cap(tmp_path: Path) -> None:
    # Verify novacloud_ops_policy.md is indexed and refusal/hedging caps confidence <= 0.45
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        "Per the NovaCloud Operations Policy, Tier-0 SEV-1 incident "
                                        "acknowledgment SLA is 5 minutes and RPO is 5 minutes."
                                    )
                                }
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 26},
            },
        )

    executor = _build_mock_executor(tmp_path, handler)
    try:
        # 1. NovaCloud policy query hits rag_retriever before Tier 2 LLM
        res = await executor.execute(
            InferRequest(query="What is the NovaCloud ops policy for SEV-1 acknowledgment SLA?")
        )
        node_map = {n.id: n for n in res.execution_graph.nodes}
        assert "rag_retriever" in node_map
        assert node_map["rag_retriever"].status == "completed"
        assert "novacloud_ops_policy.md" in node_map["rag_retriever"].metadata["sources"]

        # 2. Refusal / hedging phrases cap confidence at <= 0.45 (even with RAG chunks present)
        sample_chunks = executor.rag_retriever.retrieve(
            "NovaCloud SLA credit schedule monthly uptime", top_k=4
        ).chunks
        for phrase in (
            "The exact retention period depends on the document you are referencing.",
            "That policy detail was not provided in the prompt.",
            "I don't have access to your internal NovaCloud files.",
            "The credit cannot be calculated because the retrieved documents do not contain the SLA schedule.",
            "This figure is missing from the retrieved context.",
            "The schedule is not provided in the policy chunk, and I don't have enough information.",
            "There is no mention of that quota in the policy, and none of these excerpts address it.",
            "The retrieved excerpts do not mention any exception for staging clusters.",
        ):
            c_res = await executor.confidence_evaluator.evaluate(
                query="Under NovaCloud's SLA policy, what credit is owed?",
                answer=phrase,
                tier="tier_2_tool",
                rag_chunks=sample_chunks,
                math_result=None,
            )
            assert c_res.score <= 0.45, f"Expected <= 0.45 for '{phrase}', got {c_res.score}"

        # 3. NovaCloud SLA credit RAG + SymPy math verifies $12,000 * 0.25 = 3000
        def sla_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": (
                                            "At 98.5% monthly uptime (98.0% - 98.99% tier), "
                                            "a 25% monthly credit applies: $12,000 * 0.25 = $3,000."
                                        )
                                    }
                                ]
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 180, "candidatesTokenCount": 30},
                },
            )

        executor.llm_client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(sla_handler)
        )
        sla_res = await executor.execute(
            InferRequest(
                query="Under NovaCloud's SLA policy, if monthly uptime was 98.5% on a $12,000 invoice, how much credit is owed?"
            )
        )
        sla_nodes = {n.id: n for n in sla_res.execution_graph.nodes}
        assert sla_res.routing_decision.requires_rag is True
        assert sla_res.routing_decision.requires_math_tool is True
        assert sla_nodes["rag_retriever"].metadata["chunks_retrieved"] >= 1
        assert sla_nodes["math_sandbox"].status == "completed"
        assert sla_nodes["math_sandbox"].metadata["result"] == "3000"
        assert sla_res.metrics.confidence_score >= 0.90
    finally:
        await executor.llm_client._client.aclose()
