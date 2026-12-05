# FastAPI Async Architecture & Concurrency Patterns

## Shared HTTP Client via Lifespan
Creating a new `httpx.AsyncClient` on every incoming FastAPI request wastes TCP handshakes and TLS negotiation time. Instead, initialize a single `httpx.AsyncClient` inside FastAPI's `@asynccontextmanager async def lifespan(app)` and close it gracefully on shutdown to enable HTTP/1.1 keep-alive or HTTP/2 connection pooling.

## Handling CPU-Bound Work in Async Endpoints
Calling heavy synchronous libraries (such as PyTorch inference or large matrix operations) directly inside an `async def` route handler blocks the asyncio event loop. Small sub-30ms operations (like single-query `all-MiniLM-L6-v2` encoding) may run quickly, while heavier batch encoding or FAISS index builds should run at startup or via `asyncio.to_thread(...)`.

## SQLite Telemetry Concurrency
When logging telemetry from an async FastAPI server to SQLite:
- Enable Write-Ahead Logging (`PRAGMA journal_mode=WAL;`) and set `busy_timeout=5000` so concurrent reads do not block writes.
- Use parameterized SQL queries exclusively to prevent SQL injection and reuse compiled query plans.
