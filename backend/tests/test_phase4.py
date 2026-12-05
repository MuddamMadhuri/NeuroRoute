"""Phase 4 verification tests: benchmark_50.json, BenchmarkRunner, and POST /v1/benchmark/run."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app


def test_benchmark_50_dataset_distribution() -> None:
    settings = get_settings()
    path = settings.resolve_path(settings.benchmark_path)
    assert path.exists()
    records = json.loads(path.read_text(encoding="utf-8"))
    assert len(records) == 50

    counts = {"easy": 0, "medium": 0, "hard": 0}
    for item in records:
        counts[item["difficulty"]] += 1

    assert counts == {"easy": 20, "medium": 15, "hard": 15}


def test_benchmark_run_endpoint_and_metrics(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test")
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "bench_telemetry.db"))
    monkeypatch.setenv("TIER1_MODEL", "llama-3.1-8b-instant")
    monkeypatch.setenv("TIER2_MODEL", "gemini-3.6-flash")
    monkeypatch.setenv("TIER3_MODEL", "gemini-3.1-pro")
    monkeypatch.setenv("VERIFIER_MODEL", "llama-3.3-70b-versatile")

    get_settings.cache_clear()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = json.loads(request.content.decode("utf-8"))

        if "api.groq.com" in url:
            model = body.get("model", "")
            # Cross-model verifier JSON pass
            if model == "llama-3.3-70b-versatile":
                time.sleep(0.06)
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {"score": 0.94, "verdict": "pass", "reason": "verified"}
                                    )
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 24},
                    },
                )
            # Tier 1 fast response (query-aware so QA alignment accurately reflects relevance)
            time.sleep(0.005)
            user_msg = body["messages"][-1]["content"].lower()
            if "mona lisa" in user_msg:
                ans = "Leonardo da Vinci painted the Mona Lisa."
            elif "gold" in user_msg:
                ans = "The chemical symbol for gold is Au."
            elif "http" in user_msg:
                ans = "HTTP stands for Hypertext Transfer Protocol."
            else:
                ans = "Paris is the capital of France."
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": ans},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                },
            )

        # Gemini Tier 2 or Tier 3 (realistic latency ratio: Pro ~350ms vs Flash ~30ms)
        is_pro = "gemini-3.1-pro" in url
        time.sleep(0.35 if is_pro else 0.03)
        user_text = body["contents"][0]["parts"][0]["text"].lower()
        if "kubernetes" in user_text or "hpa" in user_text:
            g_ans = (
                "In Kubernetes HPA, scale-down operations use a default stabilizationWindowSeconds "
                "of 300 seconds (5 minutes) to prevent pod thrashing."
            )
        elif "12500" in user_text:
            g_ans = "Using the verified SymPy result, 12500 * (1 + 0.065)**8 equals 20687.44553."
        else:
            g_ans = (
                "Per the NeuroRoute architecture docs, the default confidence threshold for "
                "automatic escalation is 0.78 across Tier 1, Tier 2, and Tier 3."
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": g_ans}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 220 if is_pro else 140,
                    "candidatesTokenCount": 95 if is_pro else 50,
                },
            },
        )

    app = create_app()
    with TestClient(app) as client:
        app.state.llm_client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        )

        # Stratified 10-query benchmark run
        resp = client.post("/v1/benchmark/run?limit=10", json={"confidence_threshold": 0.78})
        assert resp.status_code == 200
        data = resp.json()
        print(
            f"\n  [benchmark] queries={data['queries_evaluated']} "
            f"latency_red={data['latency_reduction_pct']}% "
            f"cost_red={data['cost_reduction_pct']}% "
            f"tiers={data['tier_distribution']}"
        )
        assert data["queries_evaluated"] == 10
        assert len(data["items"]) == 10
        assert data["cost_reduction_pct"] > 50.0
        assert data["latency_reduction_pct"] > 0.0
        assert data["neuroroute_total_cost_usd"] < data["baseline_total_cost_usd"]
        assert sum(data["tier_distribution"].values()) == 10
        # Verify stratified slice contains easy, medium, and hard queries
        diffs = {item["difficulty"] for item in data["items"]}
        assert diffs == {"easy", "medium", "hard"}

    get_settings.cache_clear()
