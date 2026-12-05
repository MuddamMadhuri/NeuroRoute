"""Sub-30ms local complexity estimator using all-MiniLM-L6-v2 + LogisticRegression + heuristics."""

from __future__ import annotations

import json
import os
import re
import time
import warnings
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from app.config import Settings, get_settings
from app.schemas import RoutingDecision, TierName

LABEL_TO_IDX = {"easy": 0, "medium": 1, "hard": 2}
IDX_TO_WEIGHT = np.array([0.0, 0.5, 1.0], dtype=np.float32)

_MATH_EXPRESSION_RE = re.compile(
    r"(?:\d+\s*(?:\*\*|[+\-*/^])\s*\d+|"
    r"\$\s*\d[\d,]*(?:\.\d+)?|"
    r"\d+(?:\.\d+)?\s*%|"
    r"\b(?:solve|calculate|compute|evaluate|derivative|integral|integrate|factorial|sqrt|simplify|factor|credit|owed)\b)",
    re.IGNORECASE,
)

_CODE_BLOCK_RE = re.compile(
    r"(?:```|\b(?:async\s+def|def\s+\w+|class\s+\w+|SELECT\s+.+\s+FROM|import\s+\w+)\b)",
    re.IGNORECASE,
)

_RAG_KEYWORDS_RE = re.compile(
    r"\b(?:neuroroute|novacloud|ops\s*policy|knowledge\s*base|internal\s+docs?|documentation|"
    r"our\s+docs?|our\s+guide|internal\s+policy|company\s+policy|according\s+to|"
    r"policy|sla|sev-?[012]|rpo|rto|deployment\s+freeze|canary|failover|retention|snapshot|"
    r"kubernetes|hpa|vpa|keda|stabilization\s+window|faiss|indexflatip|ivfflat|hnsw|"
    r"minilm|rag|chunking|fastapi|httpx|lifespan|sqlite|wal|busy_timeout|pagedattention|"
    r"speculative\s+decoding|ttft|tpot|raft|leader\s+election|appendentries|commit\s+index|"
    r"sox|hipaa|sr\s*11-7)\b",
    re.IGNORECASE,
)

_HIGH_STAKES_RE = re.compile(
    r"\b(?:sox|hipaa|gdpr|pci-dss|basel\s*iii|fda|clinical|oncology|diagnosis|medical|"
    r"legal\s+liability|indemnit\w*|sanctions|compliance\s+audit|auditability|"
    r"security\s+threat|cryptographic|incident\s+response|byzantine|tla\+|"
    r"prove\s+formally|formal\s+proof|post-mortem|race\s+condition|deadlock|"
    r"lagrangian|smart\s+contract\s+reentrancy)\b",
    re.IGNORECASE,
)


def load_shared_embedder(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    """Load SentenceTransformer from local cache if available, otherwise download once."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


class _MiniLMEncoderWrapper(torch.nn.Module):
    """Lightweight TorchScript-traceable wrapper for mean-pooled L2-normalized embeddings."""

    def __init__(self, bert_model: torch.nn.Module) -> None:
        super().__init__()
        self.bert = bert_model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=False,
        )
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (outputs[0] * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return F.normalize(pooled, p=2, dim=1)


class ComplexityEstimator:
    """Fast local query router combining MiniLM embeddings, LogisticRegression, and heuristics."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedder: Optional[SentenceTransformer] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder
        self.classifier: Optional[LogisticRegression] = None
        self.is_ready: bool = False
        self._tokenizer = None
        self._encoder_model = None

    def load_or_train(self, force_retrain: bool = False) -> None:
        """Load embedding model and trained LogisticRegression classifier (training if absent)."""
        if self.embedder is None:
            self.embedder = load_shared_embedder("all-MiniLM-L6-v2")

        # Configure optimal CPU thread count for single-query MiniLM latency (<30ms)
        torch.set_num_threads(min(4, os.cpu_count() or 4))
        self._tokenizer = self.embedder.tokenizer
        bert_model = self.embedder[0].auto_model.eval()

        model_path = self.settings.resolve_path(self.settings.router_model_path)
        train_path = self.settings.resolve_path(self.settings.router_train_path)

        if model_path.exists() and not force_retrain:
            self.classifier = joblib.load(model_path)
        else:
            self.classifier = self._train_from_json(train_path, model_path)

        # Trace and freeze the encoder for sub-30ms single-query CPU inference
        sample_inp = self._tokenizer(
            "warmup sample query for tracing complexity router",
            return_tensors="pt",
            truncation=True,
            max_length=64,
        )
        wrapper = _MiniLMEncoderWrapper(bert_model).eval()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            traced = torch.jit.trace(
                wrapper,
                (sample_inp["input_ids"], sample_inp["attention_mask"], sample_inp["token_type_ids"]),
            )
            self._encoder_model = torch.jit.optimize_for_inference(traced)

        # Run warm-up passes across lengths so JIT/oneDNN kernels are settled before live routing
        for sample in (
            "Hi",
            "What is the capital of France?",
            "According to the NeuroRoute architecture docs, what is the default threshold?",
            "Calculate 12500 * (1 + 0.065)**8",
            "Design an end-to-end SOX compliance audit architecture with cryptographic key rotation.",
        ):
            self._encode_single(sample)
        self.is_ready = True

    def _encode_single(self, text: str) -> np.ndarray:
        """Encode a single query via TorchScript-frozen MiniLM, bypassing DataLoader overhead."""
        assert self._tokenizer is not None and self._encoder_model is not None
        encoded = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=64,
        )
        with torch.inference_mode():
            normalized = self._encoder_model(
                encoded["input_ids"],
                encoded["attention_mask"],
                encoded["token_type_ids"],
            )
        return normalized.cpu().numpy()

    def _train_from_json(self, train_path: Path, model_path: Path) -> LogisticRegression:
        if not train_path.exists():
            raise FileNotFoundError(f"Router training file not found: {train_path}")

        records = json.loads(train_path.read_text(encoding="utf-8"))
        prompts = [item["prompt"] for item in records]
        labels = [LABEL_TO_IDX[item["label"]] for item in records]

        assert self.embedder is not None
        embeddings = self.embedder.encode(
            prompts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        clf = LogisticRegression(max_iter=1000, C=1.5, random_state=42)
        clf.fit(embeddings, labels)

        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, model_path)
        return clf

    def estimate(
        self,
        query: str,
        *,
        has_image: bool = False,
        force_baseline: bool = False,
    ) -> RoutingDecision:
        """Estimate query complexity and tool/tier requirements in <30ms locally."""
        if not self.is_ready or self.embedder is None or self.classifier is None:
            raise RuntimeError("ComplexityEstimator is not initialized. Call load_or_train() first.")

        t0 = time.perf_counter()

        # 1. Local MiniLM embedding + LogisticRegression probabilities
        emb = self._encode_single(query)
        probs = self.classifier.predict_proba(emb)[0]
        base_score = float(np.dot(probs, IDX_TO_WEIGHT))

        # 2. Deterministic heuristics
        heuristics: list[str] = []
        requires_vision = bool(has_image)
        if requires_vision:
            heuristics.append("vision_input")

        requires_math_tool = bool(_MATH_EXPRESSION_RE.search(query))
        if requires_math_tool:
            heuristics.append("math_expression")

        requires_rag = bool(_RAG_KEYWORDS_RE.search(query))
        if requires_rag:
            heuristics.append("domain_rag_signal")

        has_code = bool(_CODE_BLOCK_RE.search(query))
        if has_code:
            heuristics.append("code_block")

        is_high_stakes = bool(_HIGH_STAKES_RE.search(query))
        if is_high_stakes:
            heuristics.append("high_stakes_domain")

        word_count = len(query.split())
        if word_count >= 35:
            heuristics.append("long_multi_constraint_prompt")

        # Combine classifier probability score with heuristic adjustments
        complexity_score = base_score
        if requires_math_tool or requires_rag or requires_vision or has_code:
            complexity_score = max(complexity_score, 0.45)
        if word_count >= 35:
            complexity_score = min(1.0, complexity_score + 0.12)
        if is_high_stakes:
            complexity_score = max(complexity_score, 0.85)

        complexity_score = round(max(0.0, min(1.0, complexity_score)), 4)

        # Determine initial tier
        if force_baseline:
            heuristics.append("force_baseline")
            initial_tier: TierName = "tier_3_deep"
        elif is_high_stakes or complexity_score >= 0.72:
            initial_tier = "tier_3_deep"
        elif requires_rag or requires_math_tool or requires_vision or has_code or complexity_score >= 0.38:
            initial_tier = "tier_2_tool"
        else:
            initial_tier = "tier_1_fast"

        router_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return RoutingDecision(
            complexity_score=complexity_score,
            initial_tier=initial_tier,
            final_tier=initial_tier,
            requires_rag=requires_rag,
            requires_math_tool=requires_math_tool,
            requires_vision=requires_vision,
            router_latency_ms=router_latency_ms,
            heuristics_triggered=heuristics,
        )
