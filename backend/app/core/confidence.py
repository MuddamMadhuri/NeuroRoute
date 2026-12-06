"""Objective confidence scoring (RAG groundedness, math verification, cross-model verifier)."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from app.core.complexity import ComplexityEstimator
from app.models.llm_client import UnifiedLLMClient
from app.schemas import LLMResponse, TierName
from app.tools.math_sandbox import MathResult
from app.tools.rag_retriever import RetrievedChunk

_REFUSAL_HEDGING_PATTERNS = (
    "i am not sure",
    "i'm not sure",
    "cannot verify",
    "can't verify",
    "cannot be calculated",
    "can't be calculated",
    "cannot be computed",
    "can't be computed",
    "unable to calculate",
    "do not contain",
    "don't contain",
    "do not mention",
    "does not mention",
    "doesn't mention",
    "not mention",
    "no mention of",
    "none of these excerpts",
    "i do not know",
    "i don't know",
    "insufficient information",
    "missing information",
    "missing from the retrieved context",
    "missing from the context",
    "unable to determine",
    "unable to answer",
    "need more context",
    "not enough context",
    "i don't have enough information",
    "i do not have enough information",
    "don't have enough information",
    "do not have enough information",
    "unclear from the",
    "depends on the document",
    "depends on the context",
    "depends on your document",
    "not provided in the",
    "not provided",
    "wasn't provided",
    "isn't provided",
    "not mentioned in",
    "not specified in",
    "not included in",
    "not available in",
    "i don't have access",
    "i do not have access",
    "don't have access to",
    "do not have access to",
    "no access to",
    "cannot access",
    "can't access",
    "without access to",
    "does not contain",
    "doesn't contain",
    "does not specify",
    "doesn't specify",
    "no information provided",
)
_REFUSAL_CONFIDENCE_CAP = 0.45

_CONVERSATIONAL_IDENTITY_RE = re.compile(
    r"\b(?:who\s+are\s+(?:you|u)|what\s+are\s+you|what\s+is\s+your\s+name|"
    r"hi|hello|hey|greetings|good\s+(?:morning|afternoon|evening))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ConfidenceResult:
    """Output from non-self-reported confidence evaluation."""

    score: float
    reason: str
    method: str
    latency_ms: float
    verifier_response: Optional[LLMResponse] = None


def _extract_json_score(text: str) -> Optional[tuple[float, str, str]]:
    """Parse {"score": float, "verdict": str, "reason": str} from verifier output."""
    cleaned = text.strip()
    # Strip markdown code fences if present
    fence_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not fence_match:
        return None
    try:
        payload = json.loads(fence_match.group(0))
        score = float(payload.get("score", 0.0))
        verdict = str(payload.get("verdict", "")).lower()
        reason = str(payload.get("reason", "verifier check"))
        return max(0.0, min(1.0, score)), verdict, reason
    except Exception:
        return None


def _answer_contains_math_result(answer: str, math_res: MathResult) -> bool:
    """Verify whether the LLM output reflects the SymPy-computed math result."""
    if not math_res.success or not math_res.result:
        return False

    normalized_ans = answer.replace(",", "").lower()
    target_str = math_res.result.strip().lower()
    if target_str in normalized_ans:
        return True

    if math_res.numeric_value is not None:
        # Check integer or 2-decimal rounded match
        val = math_res.numeric_value
        candidates = {
            f"{val:.2f}",
            f"{val:.1f}",
            str(round(val)),
        }
        # Also extract all numeric tokens from answer and compare within relative tolerance
        nums = re.findall(r"-?\d+(?:\.\d+)?", normalized_ans)
        for token in nums:
            try:
                if abs(float(token) - val) <= max(1e-2, abs(val) * 1e-3):
                    return True
            except ValueError:
                continue
        if any(c in normalized_ans for c in candidates):
            return True

    return False


class ConfidenceEvaluator:
    """Measures confidence via groundedness, execution checks, and cross-model verification."""

    def __init__(
        self,
        complexity_estimator: ComplexityEstimator,
        llm_client: UnifiedLLMClient,
    ) -> None:
        self.estimator = complexity_estimator
        self.llm_client = llm_client

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode multiple texts using the loaded SentenceTransformer embedder."""
        assert self.estimator.embedder is not None
        tokenizer = self.estimator.embedder.tokenizer
        model = self.estimator.embedder[0].auto_model.eval()
        encoded = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        )
        with torch.inference_mode():
            outputs = model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(
                min=1e-9
            )
            normalized = F.normalize(pooled, p=2, dim=1)
        return normalized.cpu().numpy()

    def _check_refusal_or_hedging(self, answer: str) -> bool:
        lowered = answer.lower()
        return any(phrase in lowered for phrase in _REFUSAL_HEDGING_PATTERNS)

    async def evaluate(
        self,
        *,
        query: str,
        answer: str,
        tier: TierName,
        rag_chunks: list[RetrievedChunk],
        math_result: Optional[MathResult],
        run_verifier: bool = False,
    ) -> ConfidenceResult:
        """Score answer confidence objectively without asking the LLM to self-rate."""
        t0 = time.perf_counter()
        stripped = answer.strip()

        if len(stripped) < 4:
            return ConfidenceResult(
                score=0.20,
                reason="empty_or_truncated_answer",
                method="structural_check",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        if self._check_refusal_or_hedging(stripped):
            return ConfidenceResult(
                score=min(0.42, _REFUSAL_CONFIDENCE_CAP),
                reason="refusal_or_missing_context_detected",
                method="refusal_hedging_check",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # 1. Deterministic Math Sandbox Check
        if math_result is not None:
            if math_result.success:
                matched = _answer_contains_math_result(stripped, math_result)
                if not matched:
                    return ConfidenceResult(
                        score=0.45,
                        reason=f"answer_mismatch_with_sympy_result ({math_result.result})",
                        method="math_execution_check",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
                if not run_verifier:
                    return ConfidenceResult(
                        score=0.94,
                        reason="sympy_execution_verified",
                        method="math_execution_check",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
            else:
                if not run_verifier and not rag_chunks:
                    return ConfidenceResult(
                        score=0.68,
                        reason=f"sympy_parse_incomplete ({math_result.error or 'unparsed'})",
                        method="math_execution_check",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )

        # 2. RAG Semantic Groundedness Check (Cosine similarity between retrieved chunks & answer)
        rag_score: Optional[float] = None
        if rag_chunks:
            texts = [stripped] + [c.text for c in rag_chunks]
            embs = self._encode_texts(texts)
            ans_emb = embs[0]
            chunk_embs = embs[1:]
            sims = np.dot(chunk_embs, ans_emb)
            max_sim = float(np.max(sims))
            top2_mean = float(np.mean(np.sort(sims)[-min(2, len(sims)):]))
            # Calibrate MiniLM chunk-vs-answer cosine similarity:
            # well-grounded answers typically score max_sim >= 0.55 (raw >= 0.50)
            raw_grounded = 0.75 * max_sim + 0.25 * top2_mean
            rag_score = round(max(0.0, min(1.0, (raw_grounded - 0.10) / 0.50)), 4)

            if not run_verifier:
                reason = (
                    "rag_groundedness_verified"
                    if rag_score >= 0.78
                    else f"low_rag_groundedness (sim={raw_grounded:.3f})"
                )
                return ConfidenceResult(
                    score=rag_score,
                    reason=reason,
                    method="rag_semantic_groundedness",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )

        # 3. Cross-Model Verification Pass (Tier 3 / complex / baseline)
        if run_verifier:
            evidence_lines: list[str] = []
            if rag_chunks:
                evidence_lines.append(
                    "Retrieved Context:\n"
                    + "\n".join(f"- [{c.source}] {c.text}" for c in rag_chunks)
                )
            if math_result is not None and math_result.success:
                evidence_lines.append(
                    f"SymPy Verified Math: {math_result.expression} => {math_result.result}"
                )
            evidence_block = "\n\n".join(evidence_lines) if evidence_lines else "None"

            verifier_prompt = (
                f"User Query:\n{query}\n\n"
                f"Evidence:\n{evidence_block}\n\n"
                f"Candidate Answer:\n{stripped}"
            )
            verifier_resp = await self.llm_client.generate_for_tier(
                "verifier", verifier_prompt
            )
            parsed = _extract_json_score(verifier_resp.text)
            if parsed is not None:
                v_score, verdict, v_reason = parsed
                if verdict == "fail":
                    v_score = min(v_score, 0.60)
            else:
                # Fallback if verifier responded with plain prose instead of strict JSON
                v_score = 0.85 if "pass" in verifier_resp.text.lower() else 0.75
                v_reason = "verifier_prose_parsed"

            if rag_score is not None:
                v_score = round(0.6 * v_score + 0.4 * rag_score, 4)

            return ConfidenceResult(
                score=round(v_score, 4),
                reason=v_reason,
                method="cross_model_verifier",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                verifier_response=verifier_resp,
            )

        # 4. Lightweight Query-Answer Semantic Alignment (Tier 1 / Tier 2 non-tool)
        if len(query.split()) <= 4 or _CONVERSATIONAL_IDENTITY_RE.search(query):
            return ConfidenceResult(
                score=0.90,
                reason="short_or_conversational_query_verified",
                method="semantic_qa_alignment",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        embs = self._encode_texts([query, stripped])
        qa_sim = float(np.dot(embs[0], embs[1]))
        # Calibrate MiniLM QA similarity onto [0.0, 1.0]
        aligned_score = round(max(0.0, min(1.0, 0.55 + qa_sim * 0.65)), 4)

        # Penalize suspiciously terse answers on multi-part Tier 1/2 questions
        if len(query.split()) > 12 and len(stripped.split()) < 6:
            aligned_score = min(aligned_score, 0.68)

        reason = (
            "semantic_qa_alignment_verified"
            if aligned_score >= 0.78
            else f"low_qa_alignment (sim={qa_sim:.3f})"
        )
        return ConfidenceResult(
            score=aligned_score,
            reason=reason,
            method="semantic_qa_alignment",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
