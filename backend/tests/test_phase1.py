"""Phase 1 verification tests: /v1/health and Tier 1/2/3 UnifiedLLMClient calls."""

from __future__ import annotations

import base64
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, calculate_cost_usd, is_configured_api_key
from app.main import create_app
from app.models.llm_client import MissingAPIKeyError, UnifiedLLMClient


def test_config_pricing_and_key_validation() -> None:
    assert not is_configured_api_key("")
    assert not is_configured_api_key("your_groq_api_key_here")
    assert is_configured_api_key("gsk_real_looking_key_123")

    cost = calculate_cost_usd("llama-3.1-8b-instant", input_tokens=1000, output_tokens=500)
    expected = round((1000 / 1_000_000) * 0.05 + (500 / 1_000_000) * 0.08, 8)
    assert cost == expected


def test_health_endpoint_structure() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in ("ok", "degraded")
    assert "api_keys" in body
    assert set(body["api_keys"].keys()) == {"groq", "gemini"}
    assert "tiers_configured" in body
    assert {"tier_1_fast", "tier_2_tool", "tier_3_deep", "verifier"}.issubset(
        body["tiers_configured"].keys()
    )


@pytest.mark.asyncio
async def test_missing_api_key_raises_explicit_error() -> None:
    settings = Settings(groq_api_key="", gemini_api_key="", _env_file=None)
    client = UnifiedLLMClient(settings=settings)
    try:
        with pytest.raises(MissingAPIKeyError):
            await client.generate_for_tier("tier_1_fast", "What is 2 + 2?")
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_tier_1_2_3_calls_with_mock_transport() -> None:
    captured_requests: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((str(request.url), body))

        if "api.groq.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": "Groq response OK"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 12},
                },
            )
        if "generativelanguage.googleapis.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {"parts": [{"text": "Gemini response OK"}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 18},
                },
            )
        return httpx.Response(404, json={"error": "unknown endpoint"})

    settings = Settings(
        groq_api_key="gsk_test_key",
        gemini_api_key="AIza_test_key",
        tier1_provider="groq",
        tier1_model="llama-3.1-8b-instant",
        tier2_provider="gemini",
        tier2_model="gemini-3.6-flash",
        tier3_provider="gemini",
        tier3_model="gemini-3.1-pro",
        _env_file=None,
    )
    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = UnifiedLLMClient(settings=settings, http_client=mock_http)

    try:
        # Tier 1 -> Groq llama-3.1-8b-instant
        r1 = await client.generate_for_tier("tier_1_fast", "What is the capital of France?")
        assert r1.provider == "groq"
        assert r1.model == "llama-3.1-8b-instant"
        assert r1.text == "Groq response OK"
        assert r1.input_tokens == 25
        assert r1.output_tokens == 12
        assert r1.latency_ms >= 0.0
        assert r1.cost_usd == calculate_cost_usd("llama-3.1-8b-instant", 25, 12)

        # Tier 2 -> Gemini gemini-3.6-flash (with optional multimodal base64 image)
        sample_png_b64 = base64.b64encode(b"fake-image-bytes").decode("ascii")
        r2 = await client.generate_for_tier(
            "tier_2_tool",
            "Describe this chart.",
            image_base64=f"data:image/png;base64,{sample_png_b64}",
        )
        assert r2.provider == "gemini"
        assert r2.model == "gemini-3.6-flash"
        assert r2.text == "Gemini response OK"
        assert r2.input_tokens == 40
        assert r2.output_tokens == 18
        assert r2.cost_usd == calculate_cost_usd("gemini-3.6-flash", 40, 18)

        # Tier 3 -> Gemini gemini-3.1-pro
        r3 = await client.generate_for_tier(
            "tier_3_deep", "Prove Fermat's Little Theorem."
        )
        assert r3.provider == "gemini"
        assert r3.model == "gemini-3.1-pro"
        assert r3.cost_usd == calculate_cost_usd("gemini-3.1-pro", 40, 18)
        assert len(captured_requests) == 3
    finally:
        await mock_http.aclose()
