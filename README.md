# NeuroRoute — Self-Optimizing AI Inference Architecture (SNH-AI-02)

NeuroRoute is an adaptive AI inference router and dynamic DAG execution engine built with FastAPI, local `all-MiniLM-L6-v2` + `LogisticRegression` routing, FAISS vector RAG, a safe SymPy math sandbox, automatic confidence-based tier escalation, and a React + React Flow + Recharts dashboard.

## Running Locally

### Backend
```powershell
cd neuroroute\backend
Copy-Item .env.example .env  # Add GROQ_API_KEY and GEMINI_API_KEY
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Frontend
```powershell
cd neuroroute\frontend
npm install
npm run dev
```

## Production Scalability & Feasibility
1. **Sub-15ms Semantic Caching:** Reuses the in-memory `all-MiniLM-L6-v2` encoder with a bounded LRU cache (200 entries, cosine similarity `>= 0.94`) to eliminate redundant inference at `$0.00` cost.
2. **Stateless Horizontal Scaling:** FastAPI workers paired with the local `<35ms` MiniLM + `LogisticRegression` router scale horizontally behind an API gateway with zero external routing calls.
3. **Automatic Cross-Provider Fallback:** Every Tier 1/2/3 LLM invocation automatically fails over between Groq and Gemini on timeouts (`>12s`), HTTP `429` rate limits, or `5xx` errors while recording `fallback_used` in DAG telemetry.
4. **Config-Driven Model Tiers & Budget Guardrails:** Tier models (`tiers.py`) and per-request `max_budget_usd` caps prevent runaway escalation spend in production.

## Acknowledgements
- 3D DriftWall component from React Bits (reactbits.dev).
- ElectricLogo from React Bits (reactbits.dev).
