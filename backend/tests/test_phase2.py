"""Phase 2 verification tests: <30ms routing, FAISS RAG, SymPy math sandbox, vision, and DAG builder."""

from __future__ import annotations

import base64
import statistics

import pytest
from fastapi.testclient import TestClient
from sentence_transformers import SentenceTransformer

from app.config import get_settings
from app.core.complexity import ComplexityEstimator, load_shared_embedder
from app.core.graph_builder import append_escalation_nodes, build_execution_dag
from app.main import create_app
from app.tools.math_sandbox import evaluate_math_query
from app.tools.rag_retriever import RAGRetriever
from app.tools.vision_handler import process_image_base64


@pytest.fixture(scope="module")
def shared_embedder() -> SentenceTransformer:
    return load_shared_embedder("all-MiniLM-L6-v2")


def test_complexity_router_under_30ms(shared_embedder: SentenceTransformer) -> None:
    settings = get_settings()
    estimator = ComplexityEstimator(settings=settings, embedder=shared_embedder)
    estimator.load_or_train(force_retrain=True)
    assert estimator.is_ready

    # Warm-up pass before latency benchmark
    estimator.estimate("What is the capital of France?")

    test_queries = [
        ("What is the capital of France?", "tier_1_fast"),
        ("Define photosynthesis in one sentence.", "tier_1_fast"),
        ("According to the NeuroRoute architecture docs, what is the default confidence threshold?", "tier_2_tool"),
        ("Calculate 12500 * (1 + 0.065)**8", "tier_2_tool"),
        (
            "Design an end-to-end SOX compliance audit architecture with cryptographic key rotation "
            "and HIPAA clinical triage verification.",
            "tier_3_deep",
        ),
    ]

    latencies_ms: list[float] = []
    for query, expected_tier in test_queries:
        decision = estimator.estimate(query)
        latencies_ms.append(decision.router_latency_ms)
        print(f"  [router] {decision.router_latency_ms:.2f}ms -> {decision.initial_tier} | {query[:45]}")
        assert decision.initial_tier == expected_tier, (
            f"Expected {expected_tier} for '{query}', got {decision.initial_tier} "
            f"(score={decision.complexity_score}, heuristics={decision.heuristics_triggered})"
        )
        assert decision.router_latency_ms < 30.0, (
            f"Routing took {decision.router_latency_ms}ms (>= 30ms) for '{query}'"
        )

    avg_latency = statistics.mean(latencies_ms)
    assert avg_latency < 30.0


def test_rag_retriever_returns_relevant_chunks(shared_embedder: SentenceTransformer) -> None:
    settings = get_settings()
    retriever = RAGRetriever(settings=settings, embedder=shared_embedder)
    retriever.load_or_build(force_rebuild=True)
    assert retriever.is_ready

    res = retriever.retrieve("What is Kubernetes HPA default scale-down stabilization window?", top_k=3)
    assert len(res.chunks) >= 1
    assert any("02_kubernetes_autoscaling.md" == c.source for c in res.chunks)
    assert any("300" in c.text for c in res.chunks)


def test_math_sandbox_evaluation_and_safety() -> None:
    r1 = evaluate_math_query("Calculate 12500 * (1 + 0.065)**8")
    assert r1.success
    assert r1.numeric_value == pytest.approx(20687.44553, rel=1e-4)

    r2 = evaluate_math_query("Solve x**2 - 7*x + 12 = 0")
    assert r2.success
    assert r2.result == "x = [3, 4]"

    r3 = evaluate_math_query("Compute the derivative of 3*x**3 - 5*x**2 + 4*x - 9")
    assert r3.success
    assert "9*x**2 - 10*x + 4" in (r3.result or "")

    # Reject unsafe dunder / AST constructs
    bad = evaluate_math_query("__import__('os').system('echo pwned')")
    assert not bad.success
    assert bad.error is not None


def test_vision_handler_validation() -> None:
    png_bytes = b"\x89PNG\r\n\x1a\nfakepngpayload"
    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = process_image_base64(b64)
    assert payload.valid
    assert payload.mime_type == "image/png"
    assert payload.byte_size == len(png_bytes)

    bad = process_image_base64("not-valid-base64!!!")
    assert not bad.valid


def test_dynamic_dag_builder_and_escalation(shared_embedder: SentenceTransformer) -> None:
    settings = get_settings()
    estimator = ComplexityEstimator(settings=settings, embedder=shared_embedder)
    estimator.load_or_train()

    easy_decision = estimator.estimate("What is the capital of Italy?")
    easy_dag = build_execution_dag(easy_decision)
    easy_kinds = {n.kind for n in easy_dag.nodes}
    assert "llm_tier_1" in easy_kinds
    assert "tool_rag" not in easy_kinds
    assert "tool_math" not in easy_kinds

    tool_decision = estimator.estimate(
        "According to NeuroRoute docs, compute 100 * 1.05**2 and explain."
    )
    tool_dag = build_execution_dag(tool_decision)
    tool_kinds = {n.kind for n in tool_dag.nodes}
    assert "tool_rag" in tool_kinds
    assert "tool_math" in tool_kinds

    # Escalate easy_dag from Tier 1 -> Tier 2
    new_llm_id, new_conf_id = append_escalation_nodes(
        easy_dag,
        failed_confidence_node_id="confidence_0",
        next_tier="tier_2_tool",
        step_index=1,
        reason="low_confidence",
    )
    assert new_llm_id == "llm_1"
    assert new_conf_id == "confidence_1"
    assert any(e.escalated for e in easy_dag.edges)


def test_health_reports_loaded_artifacts() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["faiss_index_loaded"] is True
    assert body["router_model_loaded"] is True
