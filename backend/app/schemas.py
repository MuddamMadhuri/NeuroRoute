"""Pydantic v2 request, response, and internal execution schemas for NeuroRoute."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

TierName = Literal["tier_1_fast", "tier_2_tool", "tier_3_deep"]
ProviderName = Literal["groq", "gemini"]
NodeStatus = Literal["pending", "running", "completed", "escalated", "skipped", "failed"]
NodeKind = Literal[
    "input",
    "semantic_cache_hit",
    "router",
    "tool_rag",
    "tool_math",
    "tool_vision",
    "llm_tier_1",
    "llm_tier_2",
    "llm_tier_3",
    "confidence_check",
    "verifier",
    "output",
]


class InferRequest(BaseModel):
    """Incoming inference request payload for POST /v1/infer."""

    query: str = Field(..., min_length=1, description="User query to route and execute.")
    image_base64: Optional[str] = Field(
        default=None, description="Optional base64-encoded image (or data URL) for multimodal queries."
    )
    image_mime_type: Optional[str] = Field(
        default=None,
        description="Optional MIME type (e.g. 'image/png', 'image/jpeg') when sending raw base64.",
    )
    max_budget_usd: Optional[float] = Field(
        default=None, ge=0.0, description="Optional soft budget cap in USD for execution."
    )
    confidence_threshold: float = Field(
        default=0.78, ge=0.0, le=1.0, description="Minimum confidence score before escalating."
    )
    force_baseline: bool = Field(
        default=False,
        description="If true, bypass dynamic routing and execute the Fixed Tier-3 Baseline.",
    )


class RoutingDecision(BaseModel):
    """Output from the <30ms complexity estimator."""

    complexity_score: float = Field(..., ge=0.0, le=1.0)
    initial_tier: TierName
    final_tier: TierName
    requires_rag: bool = False
    requires_math_tool: bool = False
    requires_vision: bool = False
    router_latency_ms: float = Field(..., ge=0.0)
    heuristics_triggered: List[str] = Field(default_factory=list)


class GraphNode(BaseModel):
    """Single node in the dynamic execution DAG."""

    id: str
    label: str
    kind: NodeKind
    status: NodeStatus = "completed"
    tier: Optional[TierName] = None
    model: Optional[str] = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    """Directed edge between execution DAG nodes."""

    id: str
    source: str
    target: str
    label: Optional[str] = None
    escalated: bool = False


class ExecutionGraph(BaseModel):
    """Full dynamic DAG rendered in the frontend React Flow canvas."""

    nodes: List[GraphNode] = Field(default_factory=list)
    edges: List[GraphEdge] = Field(default_factory=list)


class InferMetrics(BaseModel):
    """Wall-clock latency, token, cost, and escalation metrics for a request."""

    total_latency_ms: float = Field(..., ge=0.0)
    router_latency_ms: float = Field(..., ge=0.0)
    total_cost_usd: float = Field(..., ge=0.0)
    baseline_estimated_cost_usd: float = Field(..., ge=0.0)
    cost_savings_usd: float = 0.0
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    escalated: bool = False
    escalation_count: int = Field(default=0, ge=0)
    escalation_reasons: List[str] = Field(default_factory=list)


class InferResponse(BaseModel):
    """Response payload for POST /v1/infer."""

    request_id: str
    answer: str
    routing_decision: RoutingDecision
    execution_graph: ExecutionGraph
    metrics: InferMetrics


class LLMResponse(BaseModel):
    """Standardized response returned by UnifiedLLMClient."""

    text: str
    provider: ProviderName
    model: str
    tier: Optional[str] = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(..., ge=0.0)
    cost_usd: float = Field(..., ge=0.0)
    finish_reason: Optional[str] = None
    fallback_used: bool = False
    fallback_model: Optional[str] = None
    primary_error: Optional[str] = None


class TierConfigSummary(BaseModel):
    """Public summary of a configured tier for /v1/health."""

    provider: str
    model: str
    fallback_provider: Optional[str] = None
    fallback_model: Optional[str] = None
    key_configured: bool


class HealthResponse(BaseModel):
    """Response payload for GET /v1/health."""

    status: Literal["ok", "degraded"]
    version: str
    api_keys: Dict[str, bool]
    faiss_index_loaded: bool
    router_model_loaded: bool
    tiers_configured: Dict[str, TierConfigSummary]


class TelemetrySummaryResponse(BaseModel):
    """Cumulative dashboard telemetry summary for GET /v1/telemetry/summary."""

    total_requests: int = 0
    avg_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
    baseline_total_cost_usd: float = 0.0
    cost_savings_pct: float = 0.0
    escalation_rate_pct: float = 0.0
    avg_confidence_score: float = 0.0
    tier_distribution: Dict[str, int] = Field(default_factory=dict)


class BenchmarkRunRequest(BaseModel):
    """Request parameters for POST /v1/benchmark/run."""

    limit: Optional[int] = Field(default=None, ge=1, le=50)
    confidence_threshold: float = Field(default=0.78, ge=0.0, le=1.0)


class BenchmarkItemResult(BaseModel):
    """Per-query comparison result in benchmark mode."""

    id: str
    difficulty: Literal["easy", "medium", "hard"]
    query: str
    neuroroute_tier: TierName
    neuroroute_latency_ms: float
    neuroroute_cost_usd: float
    neuroroute_confidence: float
    escalated: bool
    baseline_latency_ms: float
    baseline_cost_usd: float


class BenchmarkRunResponse(BaseModel):
    """Aggregate comparison metrics for POST /v1/benchmark/run."""

    queries_evaluated: int
    neuroroute_avg_latency_ms: float
    baseline_avg_latency_ms: float
    latency_reduction_pct: float
    neuroroute_total_cost_usd: float
    baseline_total_cost_usd: float
    cost_reduction_pct: float
    escalation_rate_pct: float
    tier_distribution: Dict[str, int]
    items: List[BenchmarkItemResult] = Field(default_factory=list)
