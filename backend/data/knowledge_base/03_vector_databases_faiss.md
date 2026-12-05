# Vector Search with FAISS and MiniLM Embeddings

## Embedding Model: all-MiniLM-L6-v2
`all-MiniLM-L6-v2` maps sentences and paragraphs into a 384-dimensional dense vector space. When embeddings are L2-normalized (`normalize_embeddings=True`), the inner product between two vectors equals their cosine similarity in `[-1.0, 1.0]`.

## FAISS Index Selection
- **IndexFlatIP:** Exact inner-product search. When paired with L2-normalized vectors, it performs exact cosine similarity search with zero recall loss and sub-millisecond query latency for up to ~100,000 chunks.
- **IndexIVFFlat:** Inverted file index using k-means Voronoi cells (`nlist`) to trade a small amount of recall for faster search at 1M+ vectors (`nprobe` controls cells scanned at query time).
- **IndexHNSWFlat:** Hierarchical Navigable Small World graph providing high recall and fast approximate nearest neighbor search, at the cost of higher RAM overhead for graph links.

## RAG Chunking Best Practices
- Split technical documents into overlapping chunks of roughly 350–600 characters (or 100–200 tokens) with 15–20% overlap to preserve cross-sentence context.
- Retrieve top-k (`k=3` to `k=5`) chunks and filter out chunks below a minimum cosine similarity threshold (e.g., `0.25`) to prevent irrelevant context pollution.
