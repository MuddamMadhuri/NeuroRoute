"""FastAPI entry point, CORS configuration, and NeuroRoute REST endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import traceback
from typing import AsyncIterator, Optional

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.core.complexity import ComplexityEstimator, load_shared_embedder
from app.core.executor import InferenceExecutor
from app.core.semantic_cache import SemanticCache
from app.models.llm_client import LLMAPIError, MissingAPIKeyError, UnifiedLLMClient
from app.models.tiers import get_tier_configs, resolve_provider_and_model
from app.schemas import (
    BenchmarkRunRequest,
    BenchmarkRunResponse,
    HealthResponse,
    InferRequest,
    InferResponse,
    TelemetrySummaryResponse,
    TierConfigSummary,
)
from app.telemetry.benchmark import BenchmarkRunner
from app.telemetry.tracker import TelemetryTracker
from app.tools.rag_retriever import RAGRetriever


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize shared async clients, local ML/RAG artifacts, and SQLite telemetry."""
    settings = get_settings()
    app.state.settings = settings
    app.state.llm_client = UnifiedLLMClient(settings=settings)

    embedder = load_shared_embedder("all-MiniLM-L6-v2")
    complexity_estimator = ComplexityEstimator(settings=settings, embedder=embedder)
    complexity_estimator.load_or_train()
    rag_retriever = RAGRetriever(settings=settings, embedder=embedder)
    rag_retriever.load_or_build()

    telemetry_tracker = TelemetryTracker(settings=settings)
    telemetry_tracker.initialize()

    semantic_cache = SemanticCache(
        complexity_estimator=complexity_estimator,
        max_entries=settings.semantic_cache_max_entries,
        similarity_threshold=settings.semantic_cache_threshold,
    )

    executor = InferenceExecutor(
        settings=settings,
        complexity_estimator=complexity_estimator,
        rag_retriever=rag_retriever,
        llm_client=app.state.llm_client,
        telemetry_tracker=telemetry_tracker,
        semantic_cache=semantic_cache,
    )

    app.state.embedder = embedder
    app.state.complexity_estimator = complexity_estimator
    app.state.rag_retriever = rag_retriever
    app.state.telemetry_tracker = telemetry_tracker
    app.state.semantic_cache = semantic_cache
    app.state.executor = executor
    app.state.benchmark_runner = BenchmarkRunner(executor=executor, settings=settings)
    app.state.faiss_index_loaded = rag_retriever.is_ready
    app.state.router_model_loaded = complexity_estimator.is_ready
    try:
        yield
    finally:
        await app.state.llm_client.aclose()


def create_app() -> FastAPI:
    """Create and configure the NeuroRoute FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title="NeuroRoute — Self-Optimizing AI Inference Architecture",
        version=settings.app_version,
        description="Dynamic DAG-based adaptive AI inference router and execution engine.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.post("/v1/infer", response_model=InferResponse, tags=["Inference"])
    async def run_inference(request: InferRequest) -> InferResponse:
        """Route, execute dynamic DAG, check confidence (escalating if needed), and log telemetry."""
        executor: InferenceExecutor = app.state.executor
        try:
            return await executor.execute(request)
        except MissingAPIKeyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMAPIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/benchmark/run", response_model=BenchmarkRunResponse, tags=["Benchmark"])
    async def run_benchmark(
        limit: Optional[int] = Query(default=None, ge=1, le=50),
        body: Optional[BenchmarkRunRequest] = Body(default=None),
    ) -> BenchmarkRunResponse:
        """Run benchmark_50.json through NeuroRoute vs. Fixed Tier-3 Baseline."""
        runner: BenchmarkRunner = app.state.benchmark_runner
        effective_limit = limit if limit is not None else (body.limit if body else None)
        threshold = body.confidence_threshold if body else settings.confidence_threshold
        try:
            return await runner.run(limit=effective_limit, confidence_threshold=threshold)
        except MissingAPIKeyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMAPIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logging.getLogger("neuroroute.api").exception("Benchmark run failed")
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get(
        "/v1/telemetry/summary",
        response_model=TelemetrySummaryResponse,
        tags=["Telemetry"],
    )
    async def telemetry_summary() -> TelemetrySummaryResponse:
        """Return cumulative latency, cost savings, escalation, and tier metrics."""
        tracker: TelemetryTracker = app.state.telemetry_tracker
        return tracker.get_summary()

    @app.get("/v1/health", response_model=HealthResponse, tags=["Health"])
    async def health_check() -> HealthResponse:
        """Report API key availability, local model/index readiness, and tier config."""
        cfg: Settings = getattr(app.state, "settings", settings)
        tier_configs = get_tier_configs(cfg)

        tiers_summary: dict[str, TierConfigSummary] = {}
        for name, tier_cfg in tier_configs.items():
            active_provider, active_model = resolve_provider_and_model(tier_cfg, cfg)
            key_ok = cfg.has_groq_key if active_provider == "groq" else cfg.has_gemini_key
            tiers_summary[name] = TierConfigSummary(
                provider=active_provider,
                model=active_model,
                fallback_provider=tier_cfg.fallback_provider,
                fallback_model=tier_cfg.fallback_model,
                key_configured=key_ok,
            )

        faiss_loaded = bool(getattr(app.state, "faiss_index_loaded", False))
        router_loaded = bool(getattr(app.state, "router_model_loaded", False))
        any_key = cfg.has_groq_key or cfg.has_gemini_key
        overall_status = "ok" if (any_key and faiss_loaded and router_loaded) else "degraded"

        return HealthResponse(
            status=overall_status,
            version=cfg.app_version,
            api_keys={
                "groq": cfg.has_groq_key,
                "gemini": cfg.has_gemini_key,
            },
            faiss_index_loaded=faiss_loaded,
            router_model_loaded=router_loaded,
            tiers_configured=tiers_summary,
        )

    return app


app = create_app()
