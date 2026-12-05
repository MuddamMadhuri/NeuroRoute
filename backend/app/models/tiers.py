"""Tier definitions and provider fallback resolution for NeuroRoute."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from app.config import Settings
from app.schemas import ProviderName, TierName


@dataclass(frozen=True)
class TierConfig:
    """Configuration for a single runtime inference tier or verifier pass."""

    name: str
    provider: ProviderName
    model: str
    fallback_provider: Optional[ProviderName]
    fallback_model: Optional[str]
    temperature: float
    max_tokens: int
    system_prompt: str
    description: str


TIER_ORDER: tuple[TierName, ...] = ("tier_1_fast", "tier_2_tool", "tier_3_deep")


def next_tier(current: TierName) -> Optional[TierName]:
    """Return the next higher tier, or None if already at Tier 3."""
    idx = TIER_ORDER.index(current)
    if idx + 1 < len(TIER_ORDER):
        return TIER_ORDER[idx + 1]
    return None


def _normalize_provider(raw: str) -> ProviderName:
    lowered = raw.strip().lower()
    if lowered not in ("groq", "gemini"):
        raise ValueError(f"Unsupported LLM provider '{raw}'. Expected 'groq' or 'gemini'.")
    return lowered  # type: ignore[return-value]


def get_tier_configs(settings: Settings) -> Dict[str, TierConfig]:
    """Build runtime configurations for Tiers 1, 2, 3, and the Tier-3 cross-model verifier."""
    return {
        "tier_1_fast": TierConfig(
            name="tier_1_fast",
            provider=_normalize_provider(settings.tier1_provider),
            model=settings.tier1_model,
            fallback_provider="gemini",
            fallback_model="gemini-3.5-flash-lite",
            temperature=0.2,
            max_tokens=512,
            system_prompt=(
                "You are NeuroRoute Tier 1 (Fast Path). Answer concisely, accurately, "
                "and directly. If a question cannot be answered reliably from general "
                "knowledge without guessing, explicitly state what is missing."
            ),
            description="Easy / Fast Path low-latency inference",
        ),
        "tier_2_tool": TierConfig(
            name="tier_2_tool",
            provider=_normalize_provider(settings.tier2_provider),
            model=settings.tier2_model,
            fallback_provider="groq",
            fallback_model="openai/gpt-oss-120b",
            temperature=0.2,
            max_tokens=1024,
            system_prompt=(
                "You are NeuroRoute Tier 2 (Tool & RAG Reasoning). Synthesize any "
                "provided retrieved context, verified math outputs, or visual details "
                "faithfully without inventing unsupported facts."
            ),
            description="Moderate / RAG, Math Sandbox, and Multimodal inference",
        ),
        "tier_3_deep": TierConfig(
            name="tier_3_deep",
            provider=_normalize_provider(settings.tier3_provider),
            model=settings.tier3_model,
            fallback_provider="groq",
            fallback_model="openai/gpt-oss-120b",
            temperature=0.1,
            max_tokens=4096,
            system_prompt=(
                "You are NeuroRoute Tier 3 (Deep Reasoning). Provide a rigorous, "
                "well-structured, high-accuracy response grounded in all available "
                "evidence and explicit step-by-step verification."
            ),
            description="High-Risk / Deep Reasoning with cross-model verification",
        ),
        "verifier": TierConfig(
            name="verifier",
            provider=_normalize_provider(settings.verifier_provider),
            model=settings.verifier_model,
            fallback_provider="gemini",
            fallback_model="gemini-3.5-flash-lite",
            temperature=0.0,
            max_tokens=256,
            system_prompt=(
                "You are an independent cross-model verifier. Evaluate whether the "
                "candidate answer directly, accurately, and consistently answers the "
                "user query given any provided evidence. Respond ONLY with valid JSON: "
                '{"score": <float 0.0 to 1.0>, "verdict": "pass"|"fail", "reason": "<short>"}'
            ),
            description="Cross-model verification pass for Tier 3 / complex answers",
        ),
    }


def resolve_provider_and_model(
    tier_cfg: TierConfig, settings: Settings, requires_vision: bool = False
) -> tuple[ProviderName, str]:
    """Select active provider/model, falling back if primary key is missing or vision is needed."""
    if requires_vision:
        if settings.has_gemini_key:
            model = tier_cfg.model if tier_cfg.provider == "gemini" else (
                tier_cfg.fallback_model if tier_cfg.fallback_provider == "gemini" else "gemini-3.6-flash"
            )
            return "gemini", model
        # Keep primary if Gemini key isn't present so MissingAPIKeyError clearly names Gemini
        return "gemini", "gemini-3.6-flash"

    primary_available = (
        settings.has_groq_key if tier_cfg.provider == "groq" else settings.has_gemini_key
    )
    if primary_available:
        return tier_cfg.provider, tier_cfg.model

    if tier_cfg.fallback_provider and tier_cfg.fallback_model:
        fallback_available = (
            settings.has_groq_key
            if tier_cfg.fallback_provider == "groq"
            else settings.has_gemini_key
        )
        if fallback_available:
            return tier_cfg.fallback_provider, tier_cfg.fallback_model

    return tier_cfg.provider, tier_cfg.model
