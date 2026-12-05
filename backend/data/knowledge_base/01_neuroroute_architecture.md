# NeuroRoute Adaptive Inference Architecture

NeuroRoute is a self-optimizing AI inference engine designed to minimize end-to-end latency and token cost while preserving output accuracy. Rather than sending every prompt to a single monolithic frontier model, NeuroRoute executes a dynamic Directed Acyclic Graph (DAG) tailored to each request.

## Pipeline Stages
1. **Complexity Estimator (<30ms):** Runs locally on CPU using `all-MiniLM-L6-v2` sentence embeddings paired with a calibrated `LogisticRegression` classifier and deterministic regex/keyword heuristics. No external LLM call is made during routing.
2. **Dynamic DAG Builder:** Selects only the necessary execution nodes:
   - `tier_1_fast`: `llama-3.1-8b-instant` (Groq) or `gemini-3.5-flash-lite` for straightforward queries.
   - `tier_2_tool`: `gemini-3.6-flash` or `llama-3.3-70b-versatile` paired with optional FAISS RAG retrieval, SymPy math sandbox evaluation, or base64 vision preprocessing.
   - `tier_3_deep`: `gemini-3.1-pro` followed by an independent cross-model verification pass.
3. **Confidence Check & Automatic Escalation:** Evaluates output groundedness (cosine similarity between retrieved RAG chunks and generated answer), exact math sandbox verification, or cross-model verification. When `confidence_score < confidence_threshold` (default `0.78`) and the current tier is below Tier 3, NeuroRoute automatically escalates to the next tier and appends escalation edges to the execution graph.
4. **Telemetry Logger:** Records wall-clock latency (`time.perf_counter()`), actual input/output token counts, real USD cost, and baseline Tier-3 cost savings into SQLite.
