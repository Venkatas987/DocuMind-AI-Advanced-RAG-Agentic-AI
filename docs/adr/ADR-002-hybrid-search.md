# ADR-002: Why Hybrid Retrieval (Dense + BM25 via RRF)

## Status
Accepted

## Context
Dense embeddings capture paraphrased meaning but miss exact identifiers (e.g., `RFC 8259`, `AES-256`, `58,880`), while BM25 matches exact keywords but fails when users phrase questions naturally.

## Decision
Combine dense vector search and sparse BM25-IDF search using Qdrant's Reciprocal Rank Fusion (RRF), fetching 15 candidates before reranking.

## Measured Dev Evidence (`v3.0-real34`, `dev`, `n=51` answerable across 34 docs / 4,264 chunks)
- `baseline_dense_top5` (`none`): Hit@5 = `0.6863`, MRR = `0.5029`, nDCG@5 = `0.6222`
- `bm25_only_top5` (`none`): Hit@5 = `0.7059`, MRR = `0.4739`, nDCG@5 = `0.6076`
- `hybrid_rrf_top5` (`none`): **Hit@5 = `0.7843`** (+9.8% over dense), **MRR = `0.5797`**, **nDCG@5 = `0.7249`**
- `Hit@15` ceiling for hybrid fetch-15: **`0.8824`**

## Trade-off
Slightly higher retrieval latency than dense-only (`211.65 ms` vs `55.27 ms` p50 uncached), which is negligible compared to LLM generation latency.
