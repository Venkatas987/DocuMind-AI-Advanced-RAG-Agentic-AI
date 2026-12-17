# ADR-003: Why FlashRank Cross-Encoder Reranking (k=15)

## Status
Accepted

## Context
Bi-encoder hybrid RRF brings relevant chunks into the top 15 (`Hit@15 = 0.8824` on `dev`), but often ranks them at positions 4–15. We compared our lexical heuristic reranker against `FlashRank` (`ms-marco-MiniLM-L-12-v2`).

## Decision
Use **FlashRank** (`reranker_backend="auto"` -> `flashrank`) over **top-15** hybrid candidates, cached at module level (`_FLASHRANK_CACHE`).

## Measured Dev Evidence (`v3.0-real34`, `dev`, `n=51`)
- `hybrid_rrf_top5` (no rerank): Hit@5 = `0.7843`, MRR = `0.5797`, nDCG@5 = `0.7249`
- `hybrid_rrf_fetch15_heuristic`: Hit@5 = `0.8039`, MRR = `0.5895`, nDCG@5 = `0.7443`
- `hybrid_rrf_fetch15_flashrank` (`k=15`): **Hit@5 = `0.8235`**, **MRR = `0.7271`** (+0.1474 over top-5), **nDCG@5 = `0.8757`**
- `k=10` vs `k=15` vs `k=25`: `k=25` reached `0.8431` Hit@5 but cost `3761.11 ms` p50 (`5924.92 ms` p95) on CPU; `k=15` gives the best accuracy/latency balance (`2328.56 ms` p50).
- **Drop:** Conditional query rewriting (`k=15 + cond_rewrite`) produced identical metrics (`0.8235 / 0.7271`) and was not adopted.
