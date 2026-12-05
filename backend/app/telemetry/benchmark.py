"""Benchmark runner comparing NeuroRoute dynamic routing vs. Fixed Tier-3 Baseline."""

from __future__ import annotations

import json
from typing import Any, Optional

from app.config import Settings, get_settings
from app.core.executor import InferenceExecutor
from app.schemas import BenchmarkItemResult, BenchmarkRunResponse, InferRequest


def _select_stratified(records: list[dict[str, Any]], limit: Optional[int]) -> list[dict[str, Any]]:
    """Select all records or a stratified slice across easy/medium/hard buckets."""
    if limit is None or limit >= len(records):
        return records

    buckets: dict[str, list[dict[str, Any]]] = {"easy": [], "medium": [], "hard": []}
    for rec in records:
        diff = str(rec.get("difficulty", "medium"))
        buckets.setdefault(diff, []).append(rec)

    selected: list[dict[str, Any]] = []
    # Proportional allocation matching 20/15/15 split (~40% easy, 30% medium, 30% hard)
    order = ["easy", "medium", "hard", "easy", "medium", "hard", "easy", "medium", "hard", "easy"]
    idx_map = {k: 0 for k in buckets}
    cursor = 0

    while len(selected) < limit:
        progressed = False
        for _ in range(len(order)):
            bucket_name = order[cursor % len(order)]
            cursor += 1
            pos = idx_map.get(bucket_name, 0)
            if pos < len(buckets.get(bucket_name, [])):
                selected.append(buckets[bucket_name][pos])
                idx_map[bucket_name] = pos + 1
                progressed = True
                break
        if not progressed:
            break

    return selected


class BenchmarkRunner:
    """Evaluates benchmark_50.json through NeuroRoute and Fixed Tier-3 Baseline."""

    def __init__(
        self,
        *,
        executor: InferenceExecutor,
        settings: Optional[Settings] = None,
    ) -> None:
        self.executor = executor
        self.settings = settings or get_settings()

    def load_dataset(self, limit: Optional[int] = None) -> list[dict[str, Any]]:
        """Load benchmark queries from benchmark_50.json with optional stratified limit."""
        path = self.settings.resolve_path(self.settings.benchmark_path)
        if not path.exists():
            raise FileNotFoundError(f"Benchmark dataset not found: {path}")
        records = json.loads(path.read_text(encoding="utf-8"))
        return _select_stratified(records, limit)

    async def run(
        self,
        *,
        limit: Optional[int] = None,
        confidence_threshold: float = 0.78,
    ) -> BenchmarkRunResponse:
        """Execute selected benchmark queries against NeuroRoute and Fixed Tier-3 Baseline."""
        items_data = self.load_dataset(limit=limit)
        if not items_data:
            raise ValueError("Benchmark dataset is empty.")

        results: list[BenchmarkItemResult] = []
        tier_distribution: dict[str, int] = {
            "tier_1_fast": 0,
            "tier_2_tool": 0,
            "tier_3_deep": 0,
        }

        nr_latencies: list[float] = []
        base_latencies: list[float] = []
        nr_total_cost = 0.0
        base_total_cost = 0.0
        escalations = 0

        for item in items_data:
            query = str(item["query"])
            difficulty = item["difficulty"]
            item_id = str(item["id"])

            nr_res = await self.executor.execute(
                InferRequest(
                    query=query,
                    confidence_threshold=confidence_threshold,
                    force_baseline=False,
                ),
                log_telemetry=True,
                use_cache=False,
            )

            base_res = await self.executor.execute(
                InferRequest(
                    query=query,
                    confidence_threshold=confidence_threshold,
                    force_baseline=True,
                ),
                log_telemetry=False,
                use_cache=False,
            )

            final_tier = nr_res.routing_decision.final_tier
            tier_distribution[final_tier] = tier_distribution.get(final_tier, 0) + 1

            nr_latencies.append(nr_res.metrics.total_latency_ms)
            base_latencies.append(base_res.metrics.total_latency_ms)
            nr_total_cost += nr_res.metrics.total_cost_usd
            base_total_cost += base_res.metrics.total_cost_usd
            if nr_res.metrics.escalated:
                escalations += 1

            results.append(
                BenchmarkItemResult(
                    id=item_id,
                    difficulty=difficulty,
                    query=query,
                    neuroroute_tier=final_tier,
                    neuroroute_latency_ms=nr_res.metrics.total_latency_ms,
                    neuroroute_cost_usd=nr_res.metrics.total_cost_usd,
                    neuroroute_confidence=nr_res.metrics.confidence_score,
                    escalated=nr_res.metrics.escalated,
                    baseline_latency_ms=base_res.metrics.total_latency_ms,
                    baseline_cost_usd=base_res.metrics.total_cost_usd,
                )
            )

        count = len(results)
        nr_avg_lat = sum(nr_latencies) / count
        base_avg_lat = sum(base_latencies) / count
        latency_reduction_pct = (
            ((base_avg_lat - nr_avg_lat) / base_avg_lat) * 100.0
            if base_avg_lat > 0
            else 0.0
        )
        cost_reduction_pct = (
            ((base_total_cost - nr_total_cost) / base_total_cost) * 100.0
            if base_total_cost > 0
            else 0.0
        )
        escalation_rate_pct = (escalations / count) * 100.0

        return BenchmarkRunResponse(
            queries_evaluated=count,
            neuroroute_avg_latency_ms=round(nr_avg_lat, 2),
            baseline_avg_latency_ms=round(base_avg_lat, 2),
            latency_reduction_pct=round(latency_reduction_pct, 2),
            neuroroute_total_cost_usd=round(nr_total_cost, 8),
            baseline_total_cost_usd=round(base_total_cost, 8),
            cost_reduction_pct=round(cost_reduction_pct, 2),
            escalation_rate_pct=round(escalation_rate_pct, 2),
            tier_distribution=tier_distribution,
            items=results,
        )
