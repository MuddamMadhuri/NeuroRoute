"""Dynamic Execution DAG builder for NeuroRoute."""

from __future__ import annotations

from typing import Optional

from app.schemas import ExecutionGraph, GraphEdge, GraphNode, NodeKind, RoutingDecision, TierName

TIER_TO_NODE_KIND: dict[TierName, NodeKind] = {
    "tier_1_fast": "llm_tier_1",
    "tier_2_tool": "llm_tier_2",
    "tier_3_deep": "llm_tier_3",
}

TIER_LABELS: dict[TierName, str] = {
    "tier_1_fast": "Tier 1: Fast LLM",
    "tier_2_tool": "Tier 2: Tool & RAG LLM",
    "tier_3_deep": "Tier 3: Deep Reasoning LLM",
}


def build_cache_hit_dag(
    *,
    tier_used: TierName,
    similarity: float,
    cache_latency_ms: float,
    cached_query: str,
) -> ExecutionGraph:
    """Construct the short-circuit DAG for a semantic cache hit."""
    return ExecutionGraph(
        nodes=[
            GraphNode(id="input", label="User Query", kind="input", status="completed"),
            GraphNode(
                id="semantic_cache_hit",
                label="Semantic Cache Hit",
                kind="semantic_cache_hit",
                status="completed",
                tier=tier_used,
                latency_ms=cache_latency_ms,
                cost_usd=0.0,
                metadata={
                    "similarity": similarity,
                    "tier_used": tier_used,
                    "cached_query": cached_query,
                    "cache_hit": True,
                },
            ),
            GraphNode(id="output", label="Final Output", kind="output", status="completed"),
        ],
        edges=[
            GraphEdge(id="e-input-cache", source="input", target="semantic_cache_hit", label="hit"),
            GraphEdge(id="e-cache-output", source="semantic_cache_hit", target="output"),
        ],
    )


def build_execution_dag(
    decision: RoutingDecision, *, force_baseline: bool = False
) -> ExecutionGraph:
    """Construct the initial dynamic execution DAG tailored to a RoutingDecision."""
    nodes: list[GraphNode] = [
        GraphNode(id="input", label="User Query", kind="input", status="completed"),
        GraphNode(
            id="router",
            label="Complexity Router",
            kind="router",
            status="completed",
            latency_ms=decision.router_latency_ms,
            metadata={
                "complexity_score": decision.complexity_score,
                "heuristics": decision.heuristics_triggered,
                "initial_tier": decision.initial_tier,
            },
        ),
    ]
    edges: list[GraphEdge] = [
        GraphEdge(id="e-input-router", source="input", target="router"),
    ]

    if force_baseline:
        # Monolithic Fixed Tier-3 Baseline path
        nodes.extend(
            [
                GraphNode(
                    id="llm_t3_0",
                    label=TIER_LABELS["tier_3_deep"],
                    kind="llm_tier_3",
                    status="pending",
                    tier="tier_3_deep",
                ),
                GraphNode(
                    id="verifier_0",
                    label="Cross-Model Verifier",
                    kind="verifier",
                    status="pending",
                ),
                GraphNode(
                    id="confidence_0",
                    label="Confidence Check",
                    kind="confidence_check",
                    status="pending",
                ),
                GraphNode(id="output", label="Final Output", kind="output", status="pending"),
            ]
        )
        edges.extend(
            [
                GraphEdge(
                    id="e-router-t3",
                    source="router",
                    target="llm_t3_0",
                    label="baseline",
                ),
                GraphEdge(id="e-t3-verifier", source="llm_t3_0", target="verifier_0"),
                GraphEdge(id="e-verifier-conf", source="verifier_0", target="confidence_0"),
                GraphEdge(id="e-conf-output", source="confidence_0", target="output"),
            ]
        )
        return ExecutionGraph(nodes=nodes, edges=edges)

    # Dynamic tool nodes branched from router only when needed
    tool_node_ids: list[str] = []
    if decision.requires_rag:
        nodes.append(
            GraphNode(
                id="rag_retriever",
                label="rag_retriever (FAISS)",
                kind="tool_rag",
                status="pending",
            )
        )
        edges.append(
            GraphEdge(id="e-router-rag_retriever", source="router", target="rag_retriever", label="rag")
        )
        tool_node_ids.append("rag_retriever")

    if decision.requires_math_tool:
        nodes.append(
            GraphNode(
                id="math_sandbox",
                label="math_sandbox (SymPy)",
                kind="tool_math",
                status="pending",
            )
        )
        edges.append(
            GraphEdge(id="e-router-math_sandbox", source="router", target="math_sandbox", label="math")
        )
        tool_node_ids.append("math_sandbox")

    if decision.requires_vision:
        nodes.append(
            GraphNode(
                id="tool_vision",
                label="Vision Preprocessor",
                kind="tool_vision",
                status="pending",
            )
        )
        edges.append(
            GraphEdge(id="e-router-vision", source="router", target="tool_vision", label="vision")
        )
        tool_node_ids.append("tool_vision")

    tier = decision.initial_tier
    llm_node_id = "llm_0"
    nodes.append(
        GraphNode(
            id=llm_node_id,
            label=TIER_LABELS[tier],
            kind=TIER_TO_NODE_KIND[tier],
            status="pending",
            tier=tier,
        )
    )

    if tool_node_ids:
        for t_id in tool_node_ids:
            edges.append(GraphEdge(id=f"e-{t_id}-{llm_node_id}", source=t_id, target=llm_node_id))
    else:
        edges.append(
            GraphEdge(id=f"e-router-{llm_node_id}", source="router", target=llm_node_id, label=tier)
        )

    last_before_conf = llm_node_id
    if tier == "tier_3_deep":
        nodes.append(
            GraphNode(
                id="verifier_0",
                label="Cross-Model Verifier",
                kind="verifier",
                status="pending",
            )
        )
        edges.append(GraphEdge(id=f"e-{llm_node_id}-verifier_0", source=llm_node_id, target="verifier_0"))
        last_before_conf = "verifier_0"

    conf_node_id = "confidence_0"
    nodes.append(
        GraphNode(
            id=conf_node_id,
            label="Confidence Check",
            kind="confidence_check",
            status="pending",
        )
    )
    edges.append(GraphEdge(id=f"e-{last_before_conf}-{conf_node_id}", source=last_before_conf, target=conf_node_id))

    nodes.append(GraphNode(id="output", label="Final Output", kind="output", status="pending"))
    edges.append(GraphEdge(id=f"e-{conf_node_id}-output", source=conf_node_id, target="output"))

    return ExecutionGraph(nodes=nodes, edges=edges)


def append_escalation_nodes(
    graph: ExecutionGraph,
    *,
    failed_confidence_node_id: str,
    next_tier: TierName,
    step_index: int,
    reason: str,
    model: Optional[str] = None,
) -> tuple[str, str]:
    """Insert an escalated tier LLM node (+ verifier for Tier 3) and confidence check before output.

    Returns (new_llm_node_id, new_confidence_node_id).
    """
    # Remove the old edge pointing from failed_confidence_node_id -> output
    graph.edges = [
        edge
        for edge in graph.edges
        if not (edge.source == failed_confidence_node_id and edge.target == "output")
    ]

    new_llm_id = f"llm_{step_index}"
    new_conf_id = f"confidence_{step_index}"

    graph.nodes.append(
        GraphNode(
            id=new_llm_id,
            label=TIER_LABELS[next_tier],
            kind=TIER_TO_NODE_KIND[next_tier],
            status="pending",
            tier=next_tier,
            model=model,
        )
    )
    graph.edges.append(
        GraphEdge(
            id=f"e-{failed_confidence_node_id}-{new_llm_id}",
            source=failed_confidence_node_id,
            target=new_llm_id,
            label=f"escalate ({reason[:28]})",
            escalated=True,
        )
    )

    last_before_conf = new_llm_id
    if next_tier == "tier_3_deep":
        verifier_id = f"verifier_{step_index}"
        graph.nodes.append(
            GraphNode(
                id=verifier_id,
                label="Cross-Model Verifier",
                kind="verifier",
                status="pending",
            )
        )
        graph.edges.append(
            GraphEdge(id=f"e-{new_llm_id}-{verifier_id}", source=new_llm_id, target=verifier_id)
        )
        last_before_conf = verifier_id

    graph.nodes.append(
        GraphNode(
            id=new_conf_id,
            label="Confidence Check",
            kind="confidence_check",
            status="pending",
        )
    )
    graph.edges.append(
        GraphEdge(
            id=f"e-{last_before_conf}-{new_conf_id}",
            source=last_before_conf,
            target=new_conf_id,
        )
    )
    graph.edges.append(
        GraphEdge(id=f"e-{new_conf_id}-output", source=new_conf_id, target="output")
    )

    return new_llm_id, new_conf_id
