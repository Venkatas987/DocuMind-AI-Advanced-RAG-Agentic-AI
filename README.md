# DocuMind AI — Multimodal RAG & Agentic AI Platform

> **Live Demo:** *Pending manual Hugging Face Spaces push — see [deploy/huggingface/README.md](deploy/huggingface/README.md)*  
> **Demo Video:** *Pending recording — see 2-minute script in [docs/PORTFOLIO_AND_INTERVIEW.md](docs/PORTFOLIO_AND_INTERVIEW.md)*

DocuMind AI is an open-source, zero-cost-stack **Multimodal RAG & Agentic AI Workbench** built with **FastAPI, LangGraph, Qdrant, Docling, RapidOCR, Sentence-Transformers, FlashRank, Gemini API, and Next.js**.

![DocuMind AI Workbench](docs/screenshots/documind-workbench.png)

---

## Architecture

```mermaid
flowchart LR
    U[Upload PDF / DOCX / TXT / MD / Scan] --> P[Docling + RapidOCR + Table/Chart Extraction]
    P --> C[Chunker: 600 chars / 100 overlap + Table Titles]
    C --> E[all-MiniLM-L6-v2 Dense + BM25-IDF Sparse]
    E --> Q[(Qdrant Hybrid Store)]
    QRY[User Query] --> R[LangGraph Router]
    R --> RET[Hybrid RRF Fetch-15 + FlashRank Reranker]
    Q --> RET
    RET --> G[Stopword-Free + Score-Aware IDK Gate]
    G -->|Low relevance| IDK["I don't know"]
    G -->|Sufficient| SAN[Prompt-Injection Sanitizer & Data Delimiters]
    SAN --> LLM[Gemini API via Swappable llm.py]
    LLM --> CIT[Page-Level Verified Citations & Bounding Boxes]
```

---

## Evaluation Results (`v3.0-real34` Corpus)

All retrieval benchmarks were run on a **34-document real public corpus** (arXiv AI/RAG papers, NIST AI RMF & SSDF, OWASP LLM Top 10, IETF RFCs, official READMEs, scanned PDFs, DOCX; exact source URLs in [data/eval_corpus/corpus_manifest.json](data/eval_corpus/corpus_manifest.json)).  
Dataset: [data/eval_corpus/eval_dataset_v3.jsonl](data/eval_corpus/eval_dataset_v3.jsonl) (`122` questions: `dev = 61`, `test = 61`, with `51` answerable + `10` unanswerable per split).  
Settings were tuned on **`dev` only**; code was frozen at commit **`e95d222`** before running **`test` once**.

### Main Results Table (`dev` vs. Held-Out `test`)

| Split (n) | Pipeline | Reranker | Chunks (size/ov) | Hit@5 | Hit@15 | MRR | nDCG@5 | p50 (ms) | p95 (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `dev (n=51)` | `baseline_dense_top5` | `none` | 900 / 150 | 0.6863 | 0.6863 | 0.5029 | 0.6222 | 55.27 | 75.68 |
| `dev (n=51)` | `bm25_only_top5` | `none` | 900 / 150 | 0.7059 | 0.7059 | 0.4739 | 0.6076 | 235.35 | 274.60 |
| `dev (n=51)` | `hybrid_rrf_top5` | `none` | 900 / 150 | 0.7843 | 0.7843 | 0.5797 | 0.7249 | 211.65 | 295.09 |
| `dev (n=51)` | `hybrid_rrf_fetch15_heuristic` | `heuristic` | 900 / 150 | 0.8039 | 0.8824 | 0.5895 | 0.7443 | 88.27 | 143.90 |
| `dev (n=51)` | `hybrid_rrf_fetch15_flashrank` | `flashrank` | 900 / 150 | 0.8235 | 0.8824 | 0.7271 | 0.8757 | 1926.84 | 3304.83 |
| **`test (n=51, frozen e95d222)`** | `baseline_dense_top5` | `none` | 600 / 100 | 0.6078 | 0.6078 | 0.4886 | 0.5492 | 61.13 | 131.56 |
| **`test (n=51, frozen e95d222)`** | `bm25_only_top5` | `none` | 600 / 100 | 0.7059 | 0.7059 | 0.5340 | 0.6297 | 200.63 | 243.88 |
| **`test (n=51, frozen e95d222)`** | `hybrid_rrf_top5` | `none` | 600 / 100 | 0.7647 | 0.7647 | 0.5709 | 0.6648 | 235.21 | 294.86 |
| **`test (n=51, frozen e95d222)`** | `hybrid_rrf_fetch15_heuristic` | `heuristic` | 600 / 100 | 0.7647 | 0.8235 | 0.6291 | 0.7227 | 245.50 | 287.25 |
| **`test (n=51, frozen e95d222)`** | **`hybrid_rrf_fetch15_flashrank`** | **`flashrank`** | **600 / 100** | **0.8235** | **0.8235** | **0.7209** | **0.8215** | **1416.52** | **2452.59** |

- **Unanswerable "I don't know" gate:**
  - `dev (n=10 unanswerable, n=51 answerable)`: blocked **8/10** off-topic queries before LLM with **0/51** false refusals (down from 10/10 leaking before stopword/score tuning).
  - `test (n=10 unanswerable, frozen e95d222)`: blocked **9/10** off-topic queries deterministically before LLM.
- **Caching speed (`dev, n=51, 6,588 chunks`):** FlashRank + query-embedding caching reduced p50 retrieval latency from `1926.84 ms` to `1531.67 ms` (cold query embed) / `1459.99 ms` (cached query embed).

### Dev Ablation Study (`dev, n=51`, FlashRank)

| Experiment | Hit@5 | Hit@15 | MRR | nDCG@5 | p50 (ms) | Decision |
|---|---:|---:|---:|---:|---:|---|
| `flashrank_k10` (900/150, MiniLM) | 0.8235 | 0.8824 | 0.7163 | 0.8729 | 1219.15 | Baseline speed option |
| `flashrank_k15` (900/150, MiniLM) | 0.8235 | 0.8824 | 0.7271 | 0.8757 | 2328.56 | **Kept** |
| `flashrank_k25` (900/150, MiniLM) | 0.8431 | 0.9412 | 0.7386 | 0.8841 | 3761.11 | Dropped (too slow on CPU) |
| `flashrank_k15_cond_rewrite` | 0.8235 | 0.8824 | 0.7271 | 0.8757 | 2038.70 | Dropped (0 gain) |
| **`chunk_600_100`** | **0.8431** | **0.9020** | **0.7484** | **0.9302** | **1792.62** | **Kept (best MRR & nDCG)** |
| `chunk_1200_150` | 0.8627 | 0.9216 | 0.7229 | 0.8775 | 1726.98 | Dropped (lower MRR/nDCG) |
| `chunk_900_150_table_title` | 0.8235 | 0.8824 | 0.7408 | 0.8793 | 1628.88 | **Kept table-title prefix** |
| `embed_BAAI/bge-small-en-v1.5` | 0.7843 | 0.9020 | 0.7173 | 0.8548 | 1881.13 | Dropped (lower than MiniLM) |
| `embed_intfloat/e5-small-v2` | 0.8039 | 0.9216 | 0.7173 | 0.8586 | 1907.56 | Dropped (lower than MiniLM) |

*(Early synthetic 6-doc v1/v2 results are archived in [backend/eval_results/archive_synthetic](backend/eval_results/archive_synthetic/README.md).)*

### Error Analysis (20 Worst `dev` Questions, `n=51`)
1. **Reranker top-5 cutoff (`3` misses, `hit15=1.0`, `hit5=0.0`):** `v3_001`, `v3_002`, `v3_039` — the gold chunk was in top-15 but ranked 6–15.
2. **Vocabulary / notation mismatch (`2` misses, `hit15=0.0`):** `v3_035` (`"bar charts"` vs `"Barchart"` concatenated in Docling README), `v3_024` (`"2^53"` vs `"2**53"` in RFC 8259).
3. **Dense-corpus distraction (`3` misses, `hit15=0.0`):** `v3_045`, `v3_047`, `v3_048` — across 6,588 chunks from 14+ overlapping NLP/RAG papers, related papers crowded the top 15.
4. **Broad policy phrasing (`1` miss, `hit15=0.0`):** `v3_007` — NIST 600-1 and NIST 100-1 share accountability terminology.
5. **Low-rank hits (`8` queries, `hit5=1.0`, `MRR=0.25–0.50`):** chart captions, scanned OCR, and multi-page READMEs where the right chunk landed at ranks 2–4.

---

## Honest Limitations
- **Gemini free-tier quota:** The `500` requests/day free-tier limit on `gemini-3.5-flash-lite` was exhausted during `dev` RAGAS evaluation, so `v3` end-to-end RAGAS scores on `test` are pending quota reset.
- **CPU reranking latency:** FlashRank `ms-marco-MiniLM-L-12-v2` takes ~`1.4s` p50 on CPU (`k=15`).
- **Chart understanding:** Relies on Gemini Vision + RapidOCR; failures are now logged and surfaced as `chart not described` warnings and counted in `/api/health`.
- **Single-process local Qdrant & ephemeral HF disk:** `QDRANT_MODE=local` uses a file lock (use `QDRANT_MODE=remote` in Docker Compose); free HF Spaces sleep/restart wipes disk, mitigated by `AUTO_SEED_SAMPLE_DOCS=true`.

---

## How to Reproduce

### 1. Run Locally (Docker Compose)
```bash
cp .env.example .env   # Add GEMINI_API_KEY
docker compose up --build
```
Frontend: `http://localhost:3000` | Backend: `http://localhost:8000/api/health`

### 2. Reproduce the `v3.0-real34` Evaluation
```bash
python backend/scripts/fetch_real_corpus.py
python backend/scripts/index_eval_corpus.py
python backend/app/evaluation/runner_v3.py --split dev --skip-ragas
python backend/app/evaluation/runner_v3.py --split test --skip-ragas
```

### 3. Architecture Decision Records & Docs
- [ADR-001: Qdrant](docs/adr/ADR-001-qdrant.md) | [ADR-002: Hybrid Search](docs/adr/ADR-002-hybrid-search.md) | [ADR-003: FlashRank](docs/adr/ADR-003-flashrank-reranker.md) | [ADR-004: Embeddings & Chunking](docs/adr/ADR-004-embeddings-and-chunking.md)
- [Hugging Face Spaces Deployment Guide](deploy/huggingface/README.md)
- [Interview & Portfolio Guide](docs/PORTFOLIO_AND_INTERVIEW.md)

## License
[MIT License](LICENSE)
