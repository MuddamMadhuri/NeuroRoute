"""Unified async LLM client for Groq and Gemini with real latency & token cost tracking."""

from __future__ import annotations

import base64
import time
from typing import Any, Dict, Optional

import httpx

from app.config import Settings, calculate_cost_usd, get_settings
from app.models.tiers import get_tier_configs, resolve_provider_and_model
from app.schemas import LLMResponse, ProviderName

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class LLMClientError(Exception):
    """Base exception for LLM client failures."""


class MissingAPIKeyError(LLMClientError):
    """Raised when the required provider API key is missing or unconfigured."""


class LLMAPIError(LLMClientError):
    """Raised when an upstream LLM provider returns a non-200 or malformed response."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _strip_data_url_prefix(
    image_base64: str,
    image_mime_type: Optional[str] = None,
) -> tuple[str, str]:
    """Extract (mime_type, raw_base64) from either a raw base64 string or data URL."""
    cleaned = image_base64.strip()
    if cleaned.startswith("data:") and ";base64," in cleaned:
        header, payload = cleaned.split(";base64,", 1)
        mime_type = (image_mime_type or header[5:] or "image/png").strip()
        return mime_type, payload.strip()
    return (image_mime_type or "image/png").strip(), cleaned


class UnifiedLLMClient:
    """Async client supporting Groq and Gemini APIs via a shared httpx.AsyncClient."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self.settings.request_timeout_seconds)
        )
        self.tier_configs = get_tier_configs(self.settings)

    async def aclose(self) -> None:
        """Close the underlying httpx.AsyncClient if owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    async def generate_for_tier(
        self,
        tier: str,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        image_base64: Optional[str] = None,
        image_mime_type: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Execute an LLM completion for the specified tier config."""
        if tier not in self.tier_configs:
            raise ValueError(f"Unknown tier '{tier}'. Expected one of {list(self.tier_configs)}.")

        tier_cfg = self.tier_configs[tier]
        requires_vision = bool(image_base64)
        provider, model = resolve_provider_and_model(
            tier_cfg, self.settings, requires_vision=requires_vision
        )
        effective_system = system_prompt if system_prompt is not None else tier_cfg.system_prompt
        effective_temp = temperature if temperature is not None else tier_cfg.temperature
        effective_max_tokens = max_tokens if max_tokens is not None else tier_cfg.max_tokens

        try:
            return await self.generate(
                provider=provider,
                model=model,
                prompt=prompt,
                tier=tier,
                system_prompt=effective_system,
                image_base64=image_base64,
                image_mime_type=image_mime_type,
                temperature=effective_temp,
                max_tokens=effective_max_tokens,
            )
        except LLMAPIError as exc:
            # Automatically fail over on timeout (>12s), 429 rate limit, 5xx, or unavailable model
            fb_provider = tier_cfg.fallback_provider
            fb_model = tier_cfg.fallback_model
            if (
                fb_provider
                and fb_model
                and (fb_provider != provider or fb_model != model)
                and not (requires_vision and fb_provider != "gemini")
            ):
                fb_key_ok = (
                    self.settings.has_groq_key
                    if fb_provider == "groq"
                    else self.settings.has_gemini_key
                )
                if fb_key_ok:
                    fb_resp = await self.generate(
                        provider=fb_provider,
                        model=fb_model,
                        prompt=prompt,
                        tier=tier,
                        system_prompt=effective_system,
                        image_base64=image_base64,
                        image_mime_type=image_mime_type,
                        temperature=effective_temp,
                        max_tokens=effective_max_tokens,
                    )
                    return fb_resp.model_copy(
                        update={
                            "fallback_used": True,
                            "fallback_model": fb_model,
                            "primary_error": str(exc),
                        }
                    )
            raise

    async def generate(
        self,
        *,
        provider: ProviderName,
        model: str,
        prompt: str,
        tier: Optional[str] = None,
        system_prompt: Optional[str] = None,
        image_base64: Optional[str] = None,
        image_mime_type: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Execute an async completion against Groq or Gemini and track real metrics."""
        if provider == "groq":
            return await self._call_groq(
                model=model,
                prompt=prompt,
                tier=tier,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        if provider == "gemini":
            return await self._call_gemini(
                model=model,
                prompt=prompt,
                tier=tier,
                system_prompt=system_prompt,
                image_base64=image_base64,
                image_mime_type=image_mime_type,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        raise ValueError(f"Unsupported provider '{provider}'.")

    async def _call_groq(
        self,
        *,
        model: str,
        prompt: str,
        tier: Optional[str],
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        if not self.settings.has_groq_key:
            raise MissingAPIKeyError(
                "GROQ_API_KEY is not configured. Set it in backend/.env to call Groq models."
            )

        messages: list[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.settings.groq_api_key.strip()}",
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        try:
            response = await self._client.post(
                GROQ_API_URL,
                json=payload,
                headers=headers,
                timeout=self.settings.fallback_timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise LLMAPIError(
                f"Groq request timeout (> {self.settings.fallback_timeout_seconds}s) for '{model}': {exc}",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMAPIError(f"Groq network error for model '{model}': {exc}") from exc
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if response.status_code >= 400:
            raise LLMAPIError(
                f"Groq API error {response.status_code} for model '{model}': {response.text}",
                status_code=response.status_code,
            )

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMAPIError(f"Groq API returned no choices for model '{model}': {data}")

        message = choices[0].get("message") or {}
        text = (message.get("content") or "").strip()
        finish_reason = choices[0].get("finish_reason")
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens", 0) or 0)
        output_tokens = int(usage.get("completion_tokens", 0) or 0)

        return LLMResponse(
            text=text,
            provider="groq",
            model=model,
            tier=tier,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            cost_usd=calculate_cost_usd(model, input_tokens, output_tokens),
            finish_reason=finish_reason,
        )

    async def _call_gemini(
        self,
        *,
        model: str,
        prompt: str,
        tier: Optional[str],
        system_prompt: Optional[str],
        image_base64: Optional[str],
        image_mime_type: Optional[str],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        if not self.settings.has_gemini_key:
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is not configured. Set it in backend/.env to call Gemini models."
            )

        parts: list[Dict[str, Any]] = [{"text": prompt}]
        if image_base64:
            mime_type, raw_b64 = _strip_data_url_prefix(image_base64, image_mime_type)
            # Validate base64 cleanly before dispatching
            base64.b64decode(raw_b64, validate=True)
            parts.append({"inline_data": {"mime_type": mime_type, "data": raw_b64}})

        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        url = f"{GEMINI_API_BASE}/{model}:generateContent"
        headers = {
            "x-goog-api-key": self.settings.gemini_api_key.strip(),
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        try:
            response = await self._client.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.settings.fallback_timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise LLMAPIError(
                f"Gemini request timeout (> {self.settings.fallback_timeout_seconds}s) for '{model}': {exc}",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMAPIError(f"Gemini network error for model '{model}': {exc}") from exc
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if response.status_code >= 400:
            raise LLMAPIError(
                f"Gemini API error {response.status_code} for model '{model}': {response.text}",
                status_code=response.status_code,
            )

        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMAPIError(f"Gemini API returned no candidates for model '{model}': {data}")

        content_parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "\n".join(
            part.get("text", "") for part in content_parts if isinstance(part, dict) and part.get("text")
        ).strip()
        finish_reason = candidates[0].get("finishReason")

        usage = data.get("usageMetadata") or {}
        input_tokens = int(usage.get("promptTokenCount", 0) or 0)
        output_tokens = int(usage.get("candidatesTokenCount", 0) or 0)

        return LLMResponse(
            text=text,
            provider="gemini",
            model=model,
            tier=tier,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            cost_usd=calculate_cost_usd(model, input_tokens, output_tokens),
            finish_reason=finish_reason,
        )
