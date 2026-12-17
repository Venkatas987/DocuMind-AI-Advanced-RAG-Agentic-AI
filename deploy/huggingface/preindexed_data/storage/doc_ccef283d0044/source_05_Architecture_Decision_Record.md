# ADR-004: Hybrid Retrieval with Qdrant & Local Embeddings

## Decision
DocuMind AI pairs local `all-MiniLM-L6-v2` dense vectors (384-d) with Qdrant sparse BM25-IDF vectors fused via Reciprocal Rank Fusion (RRF), followed by reranking.

## Consequences
- Zero per-token embedding cost.
- Exact keyword and metric recall (e.g., `OPS-2026-Q4-019`) alongside semantic search.
