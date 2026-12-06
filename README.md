# NeuroRoute — Self-Optimizing AI Inference Architecture (SNH-AI-02)

NeuroRoute is an adaptive AI inference router and dynamic DAG execution engine built with FastAPI, local `all-MiniLM-L6-v2` + `LogisticRegression` routing, FAISS vector RAG, a safe SymPy math sandbox, automatic confidence-based tier escalation, and a React + React Flow + Recharts dashboard.

## Key Capabilities

1. **Sub-35ms Local Complexity Routing:** Classifies queries locally using TorchScript-traced `all-MiniLM-L6-v2` embeddings, `LogisticRegression`, and deterministic heuristics—zero external LLM calls during routing.
2. **Dynamic 3-Tier Execution & Auto-Escalation:**
   - **Tier 1 (Fast Path):** Low-latency open-weight inference via Groq for straightforward/conversational queries.
   - **Tier 2 (Tool & RAG):** Pairs Flash inference (`gemini-3.6-flash`) with FAISS knowledge-base retrieval (`top_k=4`) and AST-validated SymPy math execution.
   - **Tier 3 (Deep Verify):** Frontier reasoning backed by an independent cross-model verifier pass.
3. **Objective Confidence Scoring:** Verifies SymPy numeric results, RAG chunk-to-answer semantic groundedness, and cross-model JSON verdicts while capping missing-context refusals at `<= 0.45` so weak answers escalate automatically.
4. **Sub-15ms Semantic Caching:** Reuses the in-memory `all-MiniLM-L6-v2` encoder with a 200-entry LRU cache (cosine similarity `>= 0.94`) to serve repeat queries at `$0.00` cost.
5. **Cross-Provider Fallback & Resilient Benchmarking:** Automatically fails over between Groq and Gemini on timeouts (`12.0s` Groq / `45.0s` Gemini), HTTP `429` rate limits, or `5xx` errors, and runs sequential benchmarks with a `2.0s` inter-query delay, a single `3.0s` rate-limit retry, and per-query error isolation.
6. **Live DAG & Structured Output UI:** Visualizes every routing step, tool node, fallback, cache hit, and escalation edge with React Flow, Recharts telemetry charts, and KaTeX math rendering.

---

## Running Locally (Fresh Clone)

### 1. Clone the Repository
```bash
git clone https://github.com/MuddamMadhuri/NeuroRoute.git
cd NeuroRoute
```

### 2. Backend Setup (`backend/`)

#### Windows (PowerShell)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

#### macOS / Linux
```bash
cd backend
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Open `backend/.env` and add your API keys:
```env
GROQ_API_KEY=your_actual_groq_api_key
GEMINI_API_KEY=your_actual_gemini_api_key
```
*(Optional overrides such as `TIER1_MODEL`, `TIER2_MODEL`, `TIER3_MODEL`, and `VERIFIER_MODEL` can also be customized in `backend/.env` — see [backend/.env.example](backend/.env.example).)*

Start the FastAPI backend:
- **Windows:**
  ```powershell
  .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```
- **macOS / Linux:**
  ```bash
  .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```

### 3. Frontend Setup (`frontend/`)
Open a second terminal in the repository root:
```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```
Then open **http://127.0.0.1:5173/** in your browser (Vite proxies `/v1/*` requests to `http://127.0.0.1:8000`).

---

## Running Tests

### Backend (`pytest`)
- **Windows:** `cd backend && .\.venv\Scripts\python.exe -m pytest -q`
- **macOS / Linux:** `cd backend && .venv/bin/python -m pytest -q`

### Frontend Production Build
```bash
cd frontend
npm run build
```

---

## Setup Notes & Troubleshooting

- **API Keys Required:** `backend/.env` is excluded by `.gitignore`. Without valid `GROQ_API_KEY` and `GEMINI_API_KEY` values in `backend/.env` (or exported as environment variables), `/v1/health` reports `degraded` and `/v1/infer` returns HTTP `503`.
- **First Startup Download:** On a fresh machine without a cached Hugging Face model, the first backend boot downloads `all-MiniLM-L6-v2` (~90 MB) from Hugging Face Hub before accepting requests. Subsequent startups load from the local cache in under a second.
- **FAISS Knowledge Base:** Markdown files under `backend/data/knowledge_base/` are automatically indexed into `backend/data/faiss_index/` and rebuilt on startup whenever a document changes.
- **Free-Tier Rate Limits (Benchmark Mode):** Running **Quick Run (10 Queries)** or **Full Run (50 Queries)** against Free-Tier Groq/Gemini keys can encounter upstream HTTP `429` limits. NeuroRoute spaces queries by `2.0s`, performs a single `3.0s` retry on `429`, and isolates per-query failures so partial results still return without crashing the batch.

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/v1/health` | Reports API key readiness, FAISS index status, router status, and tier models |
| `POST` | `/v1/infer` | Routes a prompt dynamically, executes RAG/SymPy tools, checks confidence, and returns DAG + metrics |
| `POST` | `/v1/benchmark/run` | Runs `benchmark_50.json` (or `limit=10`) comparing NeuroRoute vs. Fixed Tier-3 Baseline |
| `GET` | `/v1/telemetry/summary` | Returns cumulative request count, average latency, and cost savings |

---

## Acknowledgements
- `Aurora`, `GradientText`, and `StarBorder` UI components from React Bits (reactbits.dev).
