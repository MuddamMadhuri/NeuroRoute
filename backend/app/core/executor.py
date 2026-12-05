"""Async dynamic DAG executor with tool orchestration and automatic tier escalation."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Optional

from app.config import Settings, calculate_cost_usd, get_settings
from app.core.complexity import ComplexityEstimator
from app.core.confidence import ConfidenceEvaluator
from app.core.graph_builder import (
    append_escalation_nodes,
    build_cache_hit_dag,
    build_execution_dag,
)
from app.core.semantic_cache import SemanticCache
from app.models.llm_client import UnifiedLLMClient
from app.models.tiers import next_tier
from app.schemas import (
    ExecutionGraph,
    GraphNode,
    InferMetrics,
    InferRequest,
    InferResponse,
    LLMResponse,
    RoutingDecision,
    TierName,
)
from app.telemetry.tracker import TelemetryTracker
from app.tools.math_sandbox import MathResult, evaluate_math_query
from app.tools.rag_retriever import RAGRetriever, RetrievedChunk
from app.tools.vision_handler import process_image_base64

logger = logging.getLogger("neuroroute.executor")


def _find_node(graph: ExecutionGraph, node_id: str) -> GraphNode:
    for node in graph.nodes:
        if node.id == node_id:
            return node
    raise KeyError(f"Graph node '{node_id}' not found.")


def _compose_augmented_prompt(
    query: str,
    rag_chunks: list[RetrievedChunk],
    math_result: Optional[MathResult],
) -> str:
    """Attach retrieved RAG context and SymPy verified math output to the user prompt."""
    sections: list[str] = []

    if rag_chunks:
        rag_lines = [
            f"[{c.source} | sim={c.score:.3f}] {c.text}" for c in rag_chunks
        ]
        sections.append("Retrieved Knowledge Base Context:\n" + "\n\n".join(rag_lines))

    if math_result is not None and math_result.success:
        sections.append(
            f"Verified SymPy Math Sandbox Output:\n"
            f"Expression: {math_result.expression}\n"
            f"Operation: {math_result.operation}\n"
            f"Exact Result: {math_result.result}"
        )

    if not sections:
        return query

    return (
        "\n\n".join(sections)
        + f"\n\nUser Query:\n{query}\n\n"
        + "Use the verified context/results above directly in your answer."
    )


class InferenceExecutor:
    """Orchestrates routing, tool execution, LLM inference, confidence checks, and escalation."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        complexity_estimator: ComplexityEstimator,
        rag_retriever: RAGRetriever,
        llm_client: UnifiedLLMClient,
        telemetry_tracker: TelemetryTracker,
        semantic_cache: Optional[SemanticCache] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.complexity_estimator = complexity_estimator
        self.rag_retriever = rag_retriever
        self.llm_client = llm_client
        self.telemetry_tracker = telemetry_tracker
        self.semantic_cache = semantic_cache
        self.confidence_evaluator = ConfidenceEvaluator(
            complexity_estimator=complexity_estimator,
            llm_client=llm_client,
        )

    async def execute(
        self,
        request: InferRequest,
        *,
        log_telemetry: bool = True,
        use_cache: bool = True,
    ) -> InferResponse:
        """Run end-to-end adaptive inference for one request."""
        req_t0 = time.perf_counter()
        request_id = str(uuid.uuid4())

        # 0. Semantic Cache lookup BEFORE Complexity Router (bypassed on baseline or image inputs)
        if (
            use_cache
            and self.semantic_cache is not None
            and not request.force_baseline
            and not request.image_base64
        ):
            hit = self.semantic_cache.lookup(request.query)
            if hit is not None:
                entry = hit.entry
                cache_graph = build_cache_hit_dag(
                    tier_used=entry.tier_used,
                    similarity=hit.similarity,
                    cache_latency_ms=hit.latency_ms,
                    cached_query=entry.query,
                )
                baseline_est = calculate_cost_usd(
                    self.settings.tier3_model,
                    max(entry.input_tokens, 20),
                    max(entry.output_tokens, 10),
                )
                total_ms = round((time.perf_counter() - req_t0) * 1000.0, 3)
                logger.info(
                    "DAG node semantic_cache_hit executed in %.2fms | sim=%.4f tier=%s cost=$0.00",
                    total_ms,
                    hit.similarity,
                    entry.tier_used,
                )
                cached_resp = InferResponse(
                    request_id=request_id,
                    answer=entry.answer,
                    routing_decision=RoutingDecision(
                        complexity_score=0.0,
                        initial_tier=entry.tier_used,
                        final_tier=entry.tier_used,
                        requires_rag=False,
                        requires_math_tool=False,
                        requires_vision=False,
                        router_latency_ms=0.0,
                        heuristics_triggered=["semantic_cache_hit"],
                    ),
                    execution_graph=cache_graph,
                    metrics=InferMetrics(
                        total_latency_ms=total_ms,
                        router_latency_ms=0.0,
                        total_cost_usd=0.0,
                        baseline_estimated_cost_usd=baseline_est,
                        cost_savings_usd=baseline_est,
                        input_tokens=0,
                        output_tokens=0,
                        confidence_score=entry.confidence_score,
                        escalated=False,
                        escalation_count=0,
                        escalation_reasons=[],
                    ),
                )
                # Store in cache skipped on hit; log telemetry and return immediately
                if log_telemetry:
                    self.telemetry_tracker.log_inference(
                        query=request.query,
                        response=cached_resp,
                        force_baseline=False,
                    )
                return cached_resp

        # 1. Sub-30ms complexity estimation
        decision = self.complexity_estimator.estimate(
            request.query,
            has_image=bool(request.image_base64),
            force_baseline=request.force_baseline,
        )

        # 2. Build dynamic DAG
        graph = build_execution_dag(decision, force_baseline=request.force_baseline)

        # 3. Execute required tool nodes (skipped in Fixed Tier-3 Baseline unless vision input)
        rag_chunks: list[RetrievedChunk] = []
        math_result: Optional[MathResult] = None
        validated_image_b64: Optional[str] = None
        validated_image_mime: Optional[str] = None

        if not request.force_baseline:
            if decision.requires_rag:
                rag_node = _find_node(graph, "rag_retriever")
                rag_node.status = "running"
                rag_res = self.rag_retriever.retrieve(request.query, top_k=4)
                rag_chunks = rag_res.chunks
                rag_node.status = "completed"
                rag_node.latency_ms = rag_res.latency_ms
                rag_node.metadata = {
                    "node": "rag_retriever",
                    "chunks_retrieved": len(rag_chunks),
                    "sources": [c.source for c in rag_chunks],
                    "top_score": rag_chunks[0].score if rag_chunks else 0.0,
                }
                logger.info(
                    "DAG node rag_retriever executed in %.2fms | chunks=%d sources=%s top_score=%.3f",
                    rag_res.latency_ms,
                    len(rag_chunks),
                    [c.source for c in rag_chunks],
                    rag_chunks[0].score if rag_chunks else 0.0,
                )

            if decision.requires_math_tool:
                math_node = _find_node(graph, "math_sandbox")
                math_node.status = "running"
                math_result = evaluate_math_query(
                    request.query,
                    rag_texts=[c.text for c in rag_chunks] if rag_chunks else None,
                )
                math_node.status = "completed" if math_result.success else "failed"
                math_node.latency_ms = math_result.latency_ms
                math_node.metadata = {
                    "node": "math_sandbox",
                    "expression": math_result.expression,
                    "operation": math_result.operation,
                    "result": math_result.result,
                    "error": math_result.error,
                }
                logger.info(
                    "DAG node math_sandbox executed in %.2fms | op=%s expr=%s result=%s error=%s",
                    math_result.latency_ms,
                    math_result.operation,
                    math_result.expression,
                    math_result.result,
                    math_result.error,
                )

        if request.image_base64:
            vision_res = process_image_base64(
                request.image_base64,
                image_mime_type=request.image_mime_type,
            )
            if not vision_res.valid:
                raise ValueError(vision_res.error or "Invalid image_base64 payload.")
            validated_image_b64 = vision_res.raw_base64
            validated_image_mime = vision_res.mime_type
            if not request.force_baseline and decision.requires_vision:
                v_node = _find_node(graph, "tool_vision")
                v_node.status = "completed"
                v_node.latency_ms = vision_res.latency_ms
                v_node.metadata = {
                    "mime_type": vision_res.mime_type,
                    "byte_size": vision_res.byte_size,
                }

        augmented_prompt = _compose_augmented_prompt(request.query, rag_chunks, math_result)

        # 4. Execute LLM + confidence check + automatic escalation loop
        current_tier: TierName = decision.initial_tier
        llm_node_id = "llm_t3_0" if request.force_baseline else "llm_0"
        conf_node_id = "confidence_0"
        verifier_node_id: Optional[str] = (
            "verifier_0" if (request.force_baseline or current_tier == "tier_3_deep") else None
        )

        total_cost_usd = 0.0
        total_input_tokens = 0
        total_output_tokens = 0
        escalation_reasons: list[str] = []
        step_index = 0
        last_llm_resp: Optional[LLMResponse] = None
        final_confidence_score = 0.0

        while True:
            llm_node = _find_node(graph, llm_node_id)
            llm_node.status = "running"

            llm_resp = await self.llm_client.generate_for_tier(
                current_tier,
                augmented_prompt,
                image_base64=validated_image_b64,
                image_mime_type=validated_image_mime,
            )
            last_llm_resp = llm_resp

            llm_node.status = "completed"
            llm_node.model = llm_resp.model
            llm_node.latency_ms = llm_resp.latency_ms
            llm_node.cost_usd = llm_resp.cost_usd
            llm_node.input_tokens = llm_resp.input_tokens
            llm_node.output_tokens = llm_resp.output_tokens
            llm_node.metadata = {
                "provider": llm_resp.provider,
                "finish_reason": llm_resp.finish_reason,
                "fallback_used": llm_resp.fallback_used,
                "fallback_model": llm_resp.fallback_model,
                "primary_error": llm_resp.primary_error,
            }

            total_cost_usd += llm_resp.cost_usd
            total_input_tokens += llm_resp.input_tokens
            total_output_tokens += llm_resp.output_tokens

            run_verifier = request.force_baseline or (current_tier == "tier_3_deep")
            conf_res = await self.confidence_evaluator.evaluate(
                query=request.query,
                answer=llm_resp.text,
                tier=current_tier,
                rag_chunks=rag_chunks,
                math_result=math_result,
                run_verifier=run_verifier,
            )
            final_confidence_score = conf_res.score

            if conf_res.verifier_response is not None and verifier_node_id is not None:
                v_resp = conf_res.verifier_response
                v_node = _find_node(graph, verifier_node_id)
                v_node.status = "completed"
                v_node.model = v_resp.model
                v_node.latency_ms = v_resp.latency_ms
                v_node.cost_usd = v_resp.cost_usd
                v_node.input_tokens = v_resp.input_tokens
                v_node.output_tokens = v_resp.output_tokens
                v_node.metadata = {
                    "provider": v_resp.provider,
                    "fallback_used": v_resp.fallback_used,
                    "fallback_model": v_resp.fallback_model,
                }

                total_cost_usd += v_resp.cost_usd
                total_input_tokens += v_resp.input_tokens
                total_output_tokens += v_resp.output_tokens

            conf_node = _find_node(graph, conf_node_id)
            conf_node.latency_ms = conf_res.latency_ms
            conf_node.metadata = {
                "score": conf_res.score,
                "threshold": request.confidence_threshold,
                "method": conf_res.method,
                "reason": conf_res.reason,
            }

            upcoming_tier = next_tier(current_tier)
            should_escalate = (
                not request.force_baseline
                and conf_res.score < request.confidence_threshold
                and upcoming_tier is not None
            )

            if not should_escalate:
                conf_node.status = "completed"
                break

            if request.max_budget_usd is not None and total_cost_usd >= request.max_budget_usd:
                conf_node.status = "completed"
                conf_node.metadata["budget_cap_reached"] = True
                break

            assert upcoming_tier is not None
            conf_node.status = "escalated"
            reason_msg = f"{current_tier}->{upcoming_tier}: {conf_res.reason} ({conf_res.score:.2f} < {request.confidence_threshold:.2f})"
            escalation_reasons.append(reason_msg)

            step_index += 1
            llm_node_id, conf_node_id = append_escalation_nodes(
                graph,
                failed_confidence_node_id=conf_node_id,
                next_tier=upcoming_tier,
                step_index=step_index,
                reason=conf_res.reason,
            )
            current_tier = upcoming_tier
            verifier_node_id = f"verifier_{step_index}" if current_tier == "tier_3_deep" else None

        output_node = _find_node(graph, "output")
        output_node.status = "completed"
        decision.final_tier = current_tier

        total_latency_ms = round((time.perf_counter() - req_t0) * 1000.0, 3)
        total_cost_usd = round(total_cost_usd, 8)

        assert last_llm_resp is not None
        if request.force_baseline:
            baseline_estimated_cost_usd = total_cost_usd
        else:
            baseline_estimated_cost_usd = calculate_cost_usd(
                self.settings.tier3_model,
                last_llm_resp.input_tokens,
                last_llm_resp.output_tokens,
            )

        cost_savings_usd = round(baseline_estimated_cost_usd - total_cost_usd, 8)

        response = InferResponse(
            request_id=request_id,
            answer=last_llm_resp.text,
            routing_decision=decision,
            execution_graph=graph,
            metrics=InferMetrics(
                total_latency_ms=total_latency_ms,
                router_latency_ms=decision.router_latency_ms,
                total_cost_usd=total_cost_usd,
                baseline_estimated_cost_usd=baseline_estimated_cost_usd,
                cost_savings_usd=cost_savings_usd,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                confidence_score=final_confidence_score,
                escalated=len(escalation_reasons) > 0,
                escalation_count=len(escalation_reasons),
                escalation_reasons=escalation_reasons,
            ),
        )

        # Store in semantic cache only when confidence passes threshold (and non-baseline/non-vision)
        if (
            use_cache
            and self.semantic_cache is not None
            and not request.force_baseline
            and not request.image_base64
            and final_confidence_score >= request.confidence_threshold
        ):
            self.semantic_cache.store(
                query=request.query,
                answer=last_llm_resp.text,
                tier_used=current_tier,
                input_tokens=last_llm_resp.input_tokens,
                output_tokens=last_llm_resp.output_tokens,
                confidence_score=final_confidence_score,
            )

        if log_telemetry:
            self.telemetry_tracker.log_inference(
                query=request.query,
                response=response,
                force_baseline=request.force_baseline,
            )

        return response
