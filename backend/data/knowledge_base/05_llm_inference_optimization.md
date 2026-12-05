# LLM Inference Optimization & Cascade Routing

## Latency Metrics
- **TTFT (Time to First Token):** Dominated by prompt prefill compute (`O(N)` to `O(N^2)` in prompt length `N`). Larger prompts increase TTFT directly.
- **TPOT (Time Per Output Token):** Dominated by memory bandwidth while streaming autoregressive decoding steps and reading the KV cache.
- **E2E Latency:** `TTFT + (TPOT * output_tokens)`.

## Serving Optimizations
- **PagedAttention / KV Cache Sharing:** Eliminates contiguous memory fragmentation by paging key-value tensors into fixed-size blocks, boosting batch throughput 2x–4x.
- **Continuous Batching:** Inserts new requests at iteration boundaries rather than waiting for an entire static batch to finish.
- **Speculative Decoding:** Uses a small draft model to propose `K` candidate tokens verified in parallel by a larger target model in a single forward pass, preserving the exact target output distribution.
- **Model Cascading (Dynamic Routing):** Routes easy queries directly to a fast 8B/lite model (`llama-3.1-8b-instant`) and reserves expensive 70B/Pro models (`gemini-3.1-pro`) only for complex or low-confidence cases, often reducing total inference cost by 50–80%.
