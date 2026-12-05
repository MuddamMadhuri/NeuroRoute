export type TierName = "tier_1_fast" | "tier_2_tool" | "tier_3_deep";
export type NodeStatus = "pending" | "running" | "completed" | "escalated" | "skipped" | "failed";

export interface InferRequestPayload {
  query: string;
  image_base64?: string | null;
  image_mime_type?: string | null;
  max_budget_usd?: number | null;
  confidence_threshold: number;
  force_baseline: boolean;
}

export interface RoutingDecision {
  complexity_score: number;
  initial_tier: TierName;
  final_tier: TierName;
  requires_rag: boolean;
  requires_math_tool: boolean;
  requires_vision: boolean;
  router_latency_ms: number;
  heuristics_triggered: string[];
}

export interface GraphNodeData {
  id: string;
  label: string;
  kind: string;
  status: NodeStatus;
  tier?: TierName | null;
  model?: string | null;
  latency_ms: number;
  cost_usd: number;
  input_tokens: number;
  output_tokens: number;
  metadata: Record<string, unknown>;
}

export interface GraphEdgeData {
  id: string;
  source: string;
  target: string;
  label?: string | null;
  escalated: boolean;
}

export interface ExecutionGraphPayload {
  nodes: GraphNodeData[];
  edges: GraphEdgeData[];
}

export interface InferMetrics {
  total_latency_ms: number;
  router_latency_ms: number;
  total_cost_usd: number;
  baseline_estimated_cost_usd: number;
  cost_savings_usd: number;
  input_tokens: number;
  output_tokens: number;
  confidence_score: number;
  escalated: boolean;
  escalation_count: number;
  escalation_reasons: string[];
}

export interface InferResponse {
  request_id: string;
  answer: string;
  routing_decision: RoutingDecision;
  execution_graph: ExecutionGraphPayload;
  metrics: InferMetrics;
}

export interface TelemetrySummary {
  total_requests: number;
  avg_latency_ms: number;
  total_cost_usd: number;
  baseline_total_cost_usd: number;
  cost_savings_pct: number;
  escalation_rate_pct: number;
  avg_confidence_score: number;
  tier_distribution: Record<string, number>;
}

export interface BenchmarkItemResult {
  id: string;
  difficulty: "easy" | "medium" | "hard";
  query: string;
  neuroroute_tier: TierName;
  neuroroute_latency_ms: number;
  neuroroute_cost_usd: number;
  neuroroute_confidence: number;
  escalated: boolean;
  baseline_latency_ms: number;
  baseline_cost_usd: number;
}

export interface BenchmarkRunResponse {
  queries_evaluated: number;
  neuroroute_avg_latency_ms: number;
  baseline_avg_latency_ms: number;
  latency_reduction_pct: number;
  neuroroute_total_cost_usd: number;
  baseline_total_cost_usd: number;
  cost_reduction_pct: number;
  escalation_rate_pct: number;
  tier_distribution: Record<string, number>;
  items: BenchmarkItemResult[];
}

export interface HealthResponse {
  status: "ok" | "degraded";
  version: string;
  api_keys: Record<string, boolean>;
  faiss_index_loaded: boolean;
  router_model_loaded: boolean;
  tiers_configured: Record<
    string,
    {
      provider: string;
      model: string;
      fallback_provider?: string | null;
      fallback_model?: string | null;
      key_configured: boolean;
    }
  >;
}
