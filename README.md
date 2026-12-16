# DocuMind AI — Multimodal RAG & Agentic AI Platform

DocuMind AI is a containerized multimodal document intelligence platform built with **Python, FastAPI, Docling, OCR (RapidOCR/Tesseract), Qdrant Hybrid Search, Gemini API (`langchain-google-genai`), local `sentence-transformers` embeddings, LangGraph, and Next.js (React)**.

![DocuMind AI Workbench](docs/screenshots/documind-workbench.png)

## Architecture

```mermaid
flowchart LR
    U[PDF / DOCX / TXT / Scanned PDF] --> I[Multimodal Ingestion: Docling + OCR + Gemini Vision]
    I --> C[Structure-Aware Chunking + Page & BBox Metadata]
    C --> Q[(Qdrant Hybrid Index: 384-d Dense + BM25 Sparse)]
    Q --> R[Hybrid RRF + Heuristic/FlashRank Reranker]
    R --> G[LangGraph Stateful Agent: Router -> Retrieve -> Grade -> Synthesize]
    G --> O[Grounded Answer + Verified Page Citations + Citation Viewer]
```

## Key Capabilities
1. **Multimodal Ingestion Pipeline**: Parses PDFs, DOCX, TXT, Markdown, and scanned image documents using Docling (`TableFormerMode.FAST`) + RapidOCR, extracting structured Markdown tables, chart/figure summaries (Gemini Vision + OCR fallback), and rendered PNG page thumbnails with normalized bounding boxes.
2. **Hybrid Retrieval & Citation Grounding**: Combines local `all-MiniLM-L6-v2` (384-d) dense embeddings with Qdrant native sparse BM25-IDF vectors fused via Reciprocal Rank Fusion (`Fusion.RRF`), followed by reranking, strict page-level citation verification, and an `"I don't know"` grounding rule.
3. **Stateful LangGraph Agentic Workflows**: Supports `qa`, `summarize`, `extract` (structured JSON schema), and `compare` (multi-document comparison matrix) with automatic intent routing, query-rewrite self-correction, and step-level execution traces.
4. **Interactive React Page Citation Viewer**: 3-pane Next.js workbench with Document Library, one-click sample multimodal PDFs (`Load Sample Multimodal Docs`), clickable citation chips, bounding-box overlays on rendered pages, and LangGraph trace inspection.

## Measured Evaluation Results

### 1. 60-Question Multimodal Retrieval Benchmark (Original v1)
Evaluated across 60 real question/reference pairs spanning PDFs, tables, charts, scanned OCR pages, DOCX, TXT, and Markdown (`backend/eval_results/benchmark_summary.json` & `benchmark_summary.csv`):

| Pipeline | Hit@5 | MRR | Context Recall | Context Precision | p50 Retrieval Latency | RAGAS Faithfulness* | RAGAS Context Precision* | RAGAS Context Recall* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_single_stage` (Dense only, no rerank) | 0.9000 | 0.7028 | 0.8417 | 0.7019 | 3.37 ms | 1.0000 | 0.8500 | 1.0000 |
| `hybrid_dense_bm25_rrf` (Dense + BM25 RRF) | 0.9000 | 0.7028 | 0.8417 | 0.7019 | 3.39 ms | — | — | — |
| `hybrid_rrf_plus_heuristic` (Hybrid + Reranker) | **0.9500** | **0.8228** | **0.9083** | **0.8136** | 5.28 ms | **1.0000** | **0.9167** | **1.0000** |

*\*v1 RAGAS evaluated on 10 samples using `gemini-3.5-flash-lite` as judge and local `all-MiniLM-L6-v2` embeddings. `ragas_answer_relevancy` was `null` in v1 because RAGAS defaulted to `strictness=3` (`n > 1` candidates), which `gemini-3.5-flash-lite` rejects.*

### 2. End-to-End Latency & 4-Metric RAGAS Evaluation (v2)
After switching RAGAS to `AnswerRelevancy(strictness=1)`, a separate 10-sample end-to-end evaluation (`backend/eval_results/v2_end_to_end_summary.json` & `v2_per_question_results.csv`) measured retrieval latency separately from full end-to-end latency (embedding + Qdrant hybrid search + reranking + Gemini generation):

| Stage / Metric | Measured Value |
|---|---:|
| Retrieval `Hit@5` / `MRR` (10-sample v2) | `1.0000` / `0.9500` |
| Retrieval Latency (`p50` / `p95`) | `31.03 ms` / `106.48 ms` |
| **End-to-End Latency** (`p50` / `p95` / `mean`) | **`2,534.86 ms` / `6,424.09 ms` / `5,517.97 ms`** |
| RAGAS `Faithfulness` | `1.0000` |
| RAGAS `Answer Relevancy` (`strictness=1`) | `0.4891` |
| RAGAS `Context Precision` / `Context Recall` | `0.9167` / `1.0000` |
| Avg Tokens / Question & Cost | `742.3` tokens / `$0.00` (free tier) |

*Note: `Answer Relevancy` (`0.4891`) reflects concise factual answers compared against single-candidate reverse-questions, and 2 late RAGAS jobs timed out at 60s under free-tier limits. These are initial evaluation results, not proof of production-scale performance.*

## API Reference
- `GET /api/health` — Qdrant, Gemini key, OCR, reranker, and collection status
- `POST /api/documents/upload` — Upload & ingest PDF, DOCX, TXT, MD, or scanned images
- `POST /api/documents/demo-seed` — Generate & ingest 2 sample multimodal PDFs
- `GET /api/documents` / `GET /api/documents/{doc_id}` / `DELETE /api/documents/{doc_id}`
- `GET /api/documents/{doc_id}/pages/{page_number}/image` — Rendered page PNG
- `POST /api/query` — Stateful LangGraph workflow (`auto`, `qa`, `summarize`, `extract`, `compare`)

See [docs/PORTFOLIO_AND_INTERVIEW.md](docs/PORTFOLIO_AND_INTERVIEW.md) for the 2-minute demo script, architecture walkthrough, and resume bullets.

## Quick Start (Local Development)

### 1. Configure Environment
```bash
cp .env.example .env
# Add your free GEMINI_API_KEY in .env (optional: runs in sparse/extractive fallback without a key)
```

### 2. Backend (FastAPI)
```bash
cd backend
.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

### 3. Frontend (Next.js)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000` and click **Load Sample Multimodal Docs** to test tables, charts, and scanned OCR immediately.

## Docker Compose & Free Deployment
```bash
docker compose up -d --build
```
- Frontend UI: `http://localhost:3000`
- Backend API / Docs: `http://localhost:8000/docs`
- Qdrant Dashboard: `http://localhost:6333/dashboard`

- **Free Cloud Deployment**: See [deploy/huggingface/README.md](deploy/huggingface/README.md) for Hugging Face Spaces (16 GB RAM free Docker tier).
- **AWS EC2**: See [deploy/aws/README.md](deploy/aws/README.md).

## Running Tests & Evaluation Benchmark
```bash
cd backend
.venv\Scripts\python.exe -m ruff check app tests eval
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe eval/run_benchmark.py --output-dir eval_results --max-ragas 10
```

## Limitations
- **Chart extraction**: Full quantitative chart extraction relies on Gemini Vision (`gemini-3.5-flash-lite`); when Vision is disabled or rate-limited, extraction falls back to RapidOCR on chart labels/axes (partial text).
- **Docling memory footprint**: Docling + PyTorch + RapidOCR + local `sentence-transformers` require ~2.5–3.5 GB RAM. Free 512 MB cloud tiers are insufficient; use at least 4 GB RAM (or Hugging Face Spaces 16 GB free CPU Basic).
- **Gemini free-tier rate limits**: Free-tier requests per minute are capped; `llm.py` includes retry-with-wait (`GEMINI_MAX_RETRIES=3`), and `/api/documents/upload` + `/api/query` enforce per-IP rate limits and `MAX_UPLOAD_MB=50`.
- **RAGAS `answer_relevancy`**: `gemini-3.5-flash-lite` rejects `n > 1` candidate generation, so `answer_relevancy` could not be scored with that judge model.
