# ADR-001: Why Qdrant as the Vector & Hybrid Database

## Status
Accepted

## Context
DocuMind AI needs semantic search (dense vectors), exact keyword search (sparse BM25-IDF vectors), and metadata filtering (`doc_id`, `page_number`, `element_type`, `file_type`) in one store that runs both locally on disk (for zero-cost dev/testing and Hugging Face Spaces) and as a Docker service.

## Decision
Use **Qdrant** (`qdrant-client`, `qdrant/qdrant:v1.12.5`) with named `"dense"` (384-d cosine) and `"sparse"` (IDF-modified BM25) vectors in a single collection (`documind_chunks`).

## Evidence & Trade-offs
- **Single-store hybrid:** Native `Prefetch` + `Fusion.RRF` eliminates syncing a separate BM25 index (e.g., `rank_bm25`) with a vector store.
- **Zero-cost local mode:** Runs in-process via `QDRANT_MODE=local` for CI and HF Spaces, and switches to `QDRANT_MODE=remote` in Docker Compose with no code changes.
- **Trade-off:** Local mode holds a single-process file lock (`.lock`), so multi-worker deployments must use `QDRANT_MODE=remote`.
