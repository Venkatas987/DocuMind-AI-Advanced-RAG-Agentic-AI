# DocuMind AI — Multimodal RAG & Agentic AI Platform

> **Demo Video:** [Watch the 2-minute local demo (`docs/demo/documind-ai-demo.mp4`)](docs/demo/documind-ai-demo.mp4) *(1920x1080 MP4, 2:00)*  
> **GitHub Repository:** [Venkatas987/DocuMind-AI-Advanced-RAG-Agentic-AI](https://github.com/Venkatas987/DocuMind-AI-Advanced-RAG-Agentic-AI)  
> **Run it yourself (Local):** `cp .env.example .env` (add `GEMINI_API_KEY`), then `docker compose up --build` and open `http://localhost:3000`.

## Demo Video

- **Local Demo Recording (2:00, 1920x1080 MP4):** [docs/demo/documind-ai-demo.mp4](docs/demo/documind-ai-demo.mp4) — covers the 3-pane UI, document library & preview, Q&A with clickable page citations, multimodal chart/scanned page understanding, Summarize / Extract JSON / Compare workflows, and held-out `test` retrieval results (`34` real public documents, `6,588` chunks).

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

## Evaluation Results (`v3.0-real34` Corpus, `6,588` Final Chunks)

All retrieval benchmarks were run on a **34-document real public corpus** (`6,588` chunks at final `600/100` config; exact source URLs in [data/eval_corpus/corpus_manifest.json](data/eval_corpus/corpus_manifest.json)).  
Dataset: [data/eval_corpus/eval_dataset_v3.jsonl](data/eval_corpus/eval_dataset_v3.jsonl) (`122` questions: `dev = 61`, `test = 61`, with `51` answerable + `10` unanswerable per split).  
Settings were tuned on **`dev` only**; code was frozen at commit **`e95d222`** before running **`test` once**.

### How to Read These Numbers
- **Question-level split:** `dev` and `test` questions come from the **same 34 documents** (split by question, not by document).
- **Sample size (`n = 51`):** One question moves a score by **about `0.02`** (`1/51`), so gaps under **about `0.05`** are not reliable.
- **BM25 vs. Dense:** BM25-only was as strong as or stronger than dense on both splits (`dev`: `0.7059` vs `0.6863`; `test`: `0.7059` vs `0.6078`), so dense (`all-MiniLM-L6-v2`) is the weakest part and most of hybrid's gain came from keyword search.
- **RAGAS (`gemini-3.5-flash-lite` judge, `AnswerRelevancy strictness=1`, `FlashRank k=15`, `600/100` chunks, commit `8badb22`):**
  - `dev (n=10)`: Faithfulness **`0.7667`**, Answer Relevancy **`0.5613`**, Context Precision **`0.7000`**, Context Recall **`0.6000`** *(3/10 returned `"I don't know"`, which scores 0.0 on Answer Relevancy)*.
  - `test (n=15)`: Faithfulness **`0.6822`**, Answer Relevancy **`0.6114`**, Context Precision **`0.8578`**, Context Recall **`0.9333`**.

### Held-Out `test` Results (`n = 51` answerable, `600/100` chunks, frozen commit `e95d222`, 95% Bootstrap CIs from `1,000` resamples, `seed=42`)

| Pipeline | Reranker | Hit@5 (95% CI) | Hit@15 | MRR (95% CI) | nDCG@5 (95% CI) |
|---|---|---:|---:|---:|---:|
| `baseline_dense_top5` | `none` | 0.6078 [0.4706, 0.7451] | 0.6078 | 0.4886 [0.3709, 0.6209] | 0.5492 [0.4223, 0.6864] |
| `bm25_only_top5` | `none` | 0.7059 [0.5882, 0.8235] | 0.7059 | 0.5340 [0.4078, 0.6556] | 0.6297 [0.4866, 0.7750] |
| `hybrid_rrf_top5` | `none` | 0.7647 [0.6471, 0.8627] | 0.7647 | 0.5709 [0.4614, 0.6837] | 0.6648 [0.5478, 0.7854] |
| `hybrid_rrf_fetch15_heuristic` | `heuristic` | 0.7647 [0.6471, 0.8627] | 0.8235 | 0.6291 [0.5163, 0.7369] | 0.7227 [0.5951, 0.8547] |
| **`hybrid_rrf_fetch15_flashrank`** | **`flashrank`** | **0.8235 [0.7059, 0.9216]** | **0.8235** | **0.7209 [0.6091, 0.8268]** | **0.8215 [0.6915, 0.9606]** |

- **Hybrid vs. Dense gain on `test`:** Hit@5 improved from `0.61` to `0.76` (about 16 percentage points) with Hybrid RRF, and to `0.82` with FlashRank reranking.
- **Unanswerable `"I don't know"` gate (`flashrank >= 0.005` & stopword-free `overlap >= 0.20`):**
  - `dev`: blocked **`8/10`** off-topic queries, **`0/51`** answerable false refusals.
  - `test` (frozen `e95d222`): blocked **`9/10`** off-topic queries, **`1/51`** answerable false refusals.
- **Quiet-machine final latency (`test, n = 51`, final `600/100` + `FlashRank k=15`, no competing jobs):** **`p50 = 1960.81 ms`**, **`p95 = 3370.93 ms`** *(note: earlier `dev` ablation timings ran alongside background indexing/build jobs)*.

### Dev Ablation Study (`dev, n = 51`, FlashRank)

| Experiment | Hit@5 | Hit@15 | MRR | nDCG@5 | Decision |
|---|---:|---:|---:|---:|---|
| `flashrank_k10` (900/150, MiniLM) | 0.8235 | 0.8824 | 0.7163 | 0.8729 | Speed option |
| `flashrank_k15` (900/150, MiniLM) | 0.8235 | 0.8824 | 0.7271 | 0.8757 | **Kept** |
| `flashrank_k25` (900/150, MiniLM) | 0.8431 | 0.9412 | 0.7386 | 0.8841 | Dropped (slow on CPU) |
| `flashrank_k15_cond_rewrite` | 0.8235 | 0.8824 | 0.7271 | 0.8757 | Dropped (0 gain) |
| **`chunk_600_100`** | **0.8431** | **0.9020** | **0.7484** | **0.9302** | **Kept (best MRR & nDCG)** |
| `chunk_1200_150` | 0.8627 | 0.9216 | 0.7229 | 0.8775 | Dropped (lower MRR/nDCG) |
| `chunk_900_150_table_title` | 0.8235 | 0.8824 | 0.7408 | 0.8793 | **Kept table-title prefix** |
| `embed_BAAI/bge-small-en-v1.5` | 0.7843 | 0.9020 | 0.7173 | 0.8548 | No clear winner; kept MiniLM |
| `embed_intfloat/e5-small-v2` | 0.8039 | 0.9216 | 0.7173 | 0.8586 | No clear winner; kept MiniLM |

*Note: No clear winner between embedding models; differences are within noise (`n=51`), so we kept the simpler `all-MiniLM-L6-v2`.* *(Early synthetic 6-doc results are archived in [backend/eval_results/archive_synthetic](backend/eval_results/archive_synthetic/README.md).)*

### Error Analysis (`17` Worst `dev` Questions, `n = 51`)
1. **Reranker top-5 cutoff (`3` misses, `hit15=1.0`, `hit5=0.0`):** `v3_001`, `v3_002`, `v3_039` — the gold chunk was in top-15 but ranked 6–15.
2. **Vocabulary / notation mismatch (`2` misses, `hit15=0.0`):** `v3_035` (`"bar charts"` vs `"Barchart"` in Docling README), `v3_024` (`"2^53"` vs `"2**53"` in RFC 8259).
3. **Dense-corpus distraction (`3` misses, `hit15=0.0`):** `v3_045`, `v3_047`, `v3_048` — overlapping NLP/RAG papers crowded the top 15.
4. **Broad policy phrasing (`1` miss, `hit15=0.0`):** `v3_007` — NIST 600-1 and NIST 100-1 share accountability terminology.
5. **Low-rank hits (`8` queries, `hit5=1.0`, `MRR=0.25–0.50`):** chart captions, scanned OCR, and multi-page READMEs where the right chunk landed at ranks 2–4.

---

## Honest Limitations
- **Faithfulness & Answer Relevancy:** On real technical/academic PDFs (`test, n=15`), RAGAS Faithfulness (`0.6822`) and Answer Relevancy (`0.6114`, `strictness=1`) are lower than Context Recall (`0.9333`), partly because `"I don't know"` refusals score `0.0` on Answer Relevancy.
- **CPU reranking latency & RAM:** FlashRank `ms-marco-MiniLM-L-12-v2` takes `1960.81 ms` p50 (`3370.93 ms` p95) on CPU. Measured `docker stats` across all 3 containers during live queries is `~2.11 GiB` (`backend` `1.93 GiB`, `qdrant` `98 MiB`, `frontend` `78 MiB`), so **4 GB RAM minimum** is recommended.
- **Chart understanding:** Relies on Gemini Vision + RapidOCR; failures are logged and surfaced as `chart not described` warnings and counted in `/api/health`.
- **Single-process local Qdrant & startup seeding:** `QDRANT_MODE=local` uses a file lock (use `QDRANT_MODE=remote` in Docker Compose); pre-indexed demo data + `AUTO_SEED_SAMPLE_DOCS=true` lets public deployments seed Qdrant on startup without running Docling.

---

## How to Reproduce
```bash
# 1. Run locally with Docker Compose
cp .env.example .env   # Add GEMINI_API_KEY
docker compose up --build

# 2. Reproduce v3.0-real34 evaluation
python backend/scripts/fetch_real_corpus.py
python backend/scripts/index_eval_corpus.py
python backend/app/evaluation/runner_v3.py --split dev --skip-ragas
python backend/app/evaluation/runner_v3.py --split test --skip-ragas
```

- [ADR-001: Qdrant](docs/adr/ADR-001-qdrant.md) | [ADR-002: Hybrid Search](docs/adr/ADR-002-hybrid-search.md) | [ADR-003: FlashRank](docs/adr/ADR-003-flashrank-reranker.md) | [ADR-004: Embeddings & Chunking](docs/adr/ADR-004-embeddings-and-chunking.md)
- [Demo Seed Licenses](SEED_DOCS_LICENSES.md) | [Oracle Cloud Deployment Guide](deploy/oracle/README.md) | [Interview & Demo Script](docs/PORTFOLIO_AND_INTERVIEW.md) | [MIT License](LICENSE)
