"""Central configuration, model pricing, and runtime thresholds for NeuroRoute."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_ROOT / ".env")

# USD cost per 1,000,000 tokens: {"input": float, "output": float}
MODEL_PRICING_PER_1M_TOKENS: Dict[str, Dict[str, float]] = {
    "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "openai/gpt-oss-20b": {"input": 0.075, "output": 0.30},
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
    "qwen/qwen3.8-27b": {"input": 0.20, "output": 0.60},
    "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-3.6-flash": {"input": 0.15, "output": 0.60},
    "gemini-3.1-pro": {"input": 1.25, "output": 10.00},
    "gemini-3.1-pro-preview": {"input": 1.25, "output": 10.00},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
}

_PLACEHOLDER_PREFIXES = ("your_", "replace_", "<", "sk-placeholder")


def is_configured_api_key(value: str | None) -> bool:
    """Return True if an API key is non-empty and not an example placeholder."""
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def calculate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate actual USD cost from token counts and model pricing table."""
    pricing = MODEL_PRICING_PER_1M_TOKENS.get(model)
    if pricing is None:
        return 0.0
    input_cost = (max(0, input_tokens) / 1_000_000.0) * pricing["input"]
    output_cost = (max(0, output_tokens) / 1_000_000.0) * pricing["output"]
    return round(input_cost + output_cost, 8)


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "NeuroRoute"
    app_version: str = "0.1.0"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173", "*"]
    )

    # Provider API keys
    groq_api_key: str = ""
    gemini_api_key: str = ""

    # Tier model selections
    tier1_provider: str = "groq"
    tier1_model: str = "llama-3.1-8b-instant"
    tier2_provider: str = "gemini"
    tier2_model: str = "gemini-3.6-flash"
    tier3_provider: str = "gemini"
    tier3_model: str = "gemini-3.1-pro"
    verifier_provider: str = "groq"
    verifier_model: str = "llama-3.3-70b-versatile"

    # Routing & escalation parameters
    confidence_threshold: float = 0.78
    max_budget_usd: float = 0.10
    request_timeout_seconds: float = 60.0
    fallback_timeout_seconds: float = 12.0
    gemini_timeout_seconds: float = 45.0
    semantic_cache_max_entries: int = 200
    semantic_cache_threshold: float = 0.94

    # Local artifact & storage paths (relative to backend root when not absolute)
    sqlite_db_path: str = "data/telemetry.db"
    router_model_path: str = "data/router_model.joblib"
    router_train_path: str = "data/router_train.json"
    faiss_index_dir: str = "data/faiss_index"
    knowledge_base_dir: str = "data/knowledge_base"
    benchmark_path: str = "data/benchmark_50.json"

    def resolve_path(self, relative_or_abs: str) -> Path:
        """Resolve a configured path relative to the backend root directory."""
        path = Path(relative_or_abs)
        return path if path.is_absolute() else BACKEND_ROOT / path

    @property
    def has_groq_key(self) -> bool:
        return is_configured_api_key(self.groq_api_key)

    @property
    def has_gemini_key(self) -> bool:
        return is_configured_api_key(self.gemini_api_key)


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
