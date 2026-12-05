"""SQLite telemetry logger and cumulative summary aggregator for NeuroRoute."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import Settings, get_settings
from app.schemas import InferResponse, TelemetrySummaryResponse


class TelemetryTracker:
    """Persists real latency, token usage, cost, and escalation records in SQLite (WAL mode)."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.db_path: Path = self.settings.resolve_path(self.settings.sqlite_db_path)
        self._initialized = False

    def initialize(self) -> None:
        """Create SQLite database directory and telemetry table if missing."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inference_telemetry (
                    request_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    query TEXT NOT NULL,
                    initial_tier TEXT NOT NULL,
                    final_tier TEXT NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    router_latency_ms REAL NOT NULL,
                    total_cost_usd REAL NOT NULL,
                    baseline_estimated_cost_usd REAL NOT NULL,
                    cost_savings_usd REAL NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    confidence_score REAL NOT NULL,
                    escalated INTEGER NOT NULL,
                    escalation_count INTEGER NOT NULL,
                    escalation_reasons TEXT NOT NULL,
                    force_baseline INTEGER NOT NULL
                )
                """
            )
            conn.commit()
        self._initialized = True

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def log_inference(
        self,
        *,
        query: str,
        response: InferResponse,
        force_baseline: bool,
    ) -> None:
        """Persist one completed inference execution record."""
        if not self._initialized:
            self.initialize()

        created_at = datetime.now(timezone.utc).isoformat()
        m = response.metrics
        rd = response.routing_decision

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO inference_telemetry (
                    request_id, created_at, query, initial_tier, final_tier,
                    total_latency_ms, router_latency_ms, total_cost_usd,
                    baseline_estimated_cost_usd, cost_savings_usd,
                    input_tokens, output_tokens, confidence_score,
                    escalated, escalation_count, escalation_reasons, force_baseline
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    response.request_id,
                    created_at,
                    query,
                    rd.initial_tier,
                    rd.final_tier,
                    m.total_latency_ms,
                    m.router_latency_ms,
                    m.total_cost_usd,
                    m.baseline_estimated_cost_usd,
                    m.cost_savings_usd,
                    m.input_tokens,
                    m.output_tokens,
                    m.confidence_score,
                    1 if m.escalated else 0,
                    m.escalation_count,
                    json.dumps(m.escalation_reasons),
                    1 if force_baseline else 0,
                ),
            )
            conn.commit()

    def get_summary(self) -> TelemetrySummaryResponse:
        """Compute cumulative telemetry aggregates for GET /v1/telemetry/summary."""
        if not self._initialized:
            self.initialize()

        with self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    COALESCE(AVG(total_latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(SUM(total_cost_usd), 0.0) AS total_cost_usd,
                    COALESCE(SUM(baseline_estimated_cost_usd), 0.0) AS baseline_total_cost_usd,
                    COALESCE(AVG(confidence_score), 0.0) AS avg_confidence_score,
                    COALESCE(SUM(escalated), 0) AS total_escalated
                FROM inference_telemetry
                """
            ).fetchone()

            tier_rows = conn.execute(
                """
                SELECT final_tier, COUNT(*) AS cnt
                FROM inference_telemetry
                GROUP BY final_tier
                """
            ).fetchall()

        total_requests = int(agg["total_requests"])
        total_cost = float(agg["total_cost_usd"])
        baseline_cost = float(agg["baseline_total_cost_usd"])
        cost_savings_pct = (
            round(((baseline_cost - total_cost) / baseline_cost) * 100.0, 2)
            if baseline_cost > 0
            else 0.0
        )
        escalation_rate_pct = (
            round((int(agg["total_escalated"]) / total_requests) * 100.0, 2)
            if total_requests > 0
            else 0.0
        )

        tier_distribution: dict[str, int] = {
            "tier_1_fast": 0,
            "tier_2_tool": 0,
            "tier_3_deep": 0,
        }
        for row in tier_rows:
            tier_distribution[str(row["final_tier"])] = int(row["cnt"])

        return TelemetrySummaryResponse(
            total_requests=total_requests,
            avg_latency_ms=round(float(agg["avg_latency_ms"]), 2),
            total_cost_usd=round(total_cost, 8),
            baseline_total_cost_usd=round(baseline_cost, 8),
            cost_savings_pct=cost_savings_pct,
            escalation_rate_pct=escalation_rate_pct,
            avg_confidence_score=round(float(agg["avg_confidence_score"]), 4),
            tier_distribution=tier_distribution,
        )
