# DocuMind AI — Demo Script, Interview Guide & Resume Bullets

## 1. Two-Minute Demo Video Script

- **0:00–0:20 | Problem & Intro:**
  "Hi, I'm [Your Name], and this is **DocuMind AI** — a multimodal RAG and agentic document intelligence platform built with Python, FastAPI, Docling, Qdrant, LangGraph, Gemini, and Next.js. Standard RAG chatbots break on tables, charts, and scanned PDFs, and they hallucinate without verifiable page sources. DocuMind AI solves both."
- **0:20–0:45 | Multimodal Ingestion:**
  "On the left is the Document Library. I can upload PDFs, DOCX, TXT, or scanned files—or click **Load Sample Multimodal Docs**. Behind the scenes, Docling extracts text and Markdown tables, RapidOCR reads scanned pages, Gemini Vision summarizes charts, and every page is rendered to PNG with bounding boxes."
- **0:45–1:15 | Hybrid Retrieval & Page Citations:**
  "Let's ask a table-and-chart question: *'What was AI Inference API revenue and YoY growth in Q3 2026?'* Qdrant fuses 384-d `all-MiniLM-L6-v2` dense vectors with BM25 sparse vectors using Reciprocal Rank Fusion, then reranks the top candidates. Clicking the citation chip `[2] p.2 TABLE` jumps the right-hand **Page Citation Viewer** directly to page 2 with a bounding-box highlight and the exact extracted Markdown table."
- **1:15–1:45 | Stateful LangGraph Workflows:**
  "DocuMind AI supports four LangGraph workflows—**Q&A**, **Summarize**, **Extract JSON**, and **Compare**—plus an **Auto** router, a context-grading retry loop, and an explicit `'I don't know'` rule for out-of-scope questions. In Compare mode, it builds a side-by-side comparison matrix across Q3 actuals and Q4 guidance."
- **1:45–2:00 | Evaluation & Engineering Rigor:**
  "I benchmarked Baseline vs Hybrid vs Hybrid + Reranker across 60 multimodal questions, improving Hit@5 from 90.0% to 95.0% and MRR from 0.7028 to 0.8228, and evaluated answer quality with RAGAS. Everything runs in Docker with GitHub Actions CI."

---

## 2. Technical Interview Explanation (System & Architecture)

### High-Level Architecture
1. **Ingestion (`backend/app/ingestion/`):**
   - Renders every document page to PNG (`pypdfium2` / `Pillow`) for visual citation grounding.
   - Parses PDFs, DOCX, TXT, Markdown, and images using **Docling** (`TableFormerMode.FAST`) + **RapidOCR** + **Gemini Vision** (for charts/figures), preserving `page_number`, `section`, `element_type`, and normalized `bbox`.
2. **Hybrid Retrieval (`backend/app/retrieval/`):**
   - Indexes each chunk in **Qdrant** with two named vectors: a 384-dimensional dense vector (`all-MiniLM-L6-v2`) and a sparse BM25-IDF vector.
   - Queries prefetch from both branches and fuse via **Reciprocal Rank Fusion (RRF)** (`Fusion.RRF`), followed by **FlashRank / heuristic reranking**.
3. **Agentic Orchestration (`backend/app/agents/`):**
   - A stateful **LangGraph** `StateGraph` (`router -> retrieve -> grade_context -> [rewrite loop | qa | summarize | extract | compare]`) with `MemorySaver` checkpointing, strict citation verification, and `"I don't know"` fallback.
4. **Frontend (`frontend/`):**
   - 3-pane React/Next.js workbench: Document Library, Agent Workspace, and interactive Page Citation Viewer.

### Why Hybrid Search + RRF + Reranking?
- **Dense search** captures semantic meaning (e.g., *"GPU cluster spend"* matching *"accelerators capital allocation"*), but can miss exact IDs, ticker codes, or numbers (`OPS-2026-Q4-019`, `68.4%`).
- **BM25 sparse search** catches exact keywords and numbers.
- **RRF** combines rankings from both without needing fragile score normalization across cosine similarity and BM25.
- **Reranking** inspects the query and candidate text together to push the most relevant chunk to rank #1—raising MRR from `0.7028` to `0.8228` on our 60-question benchmark.

---

## 3. Accurate Resume Bullet Points

**DocuMind AI — Multimodal RAG & Agentic AI Platform**  
*Python, FastAPI, LangGraph, Qdrant, Gemini API, Sentence Transformers, Docling, RapidOCR, Next.js, Docker*
- **Multimodal Ingestion Pipeline:** Engineered a containerized FastAPI document platform parsing PDFs, DOCX, TXT, tables, charts, and scanned pages via Docling, RapidOCR, and Gemini Vision while preserving page numbers and bounding-box coordinates.
- **Hybrid Retrieval & Citation Grounding:** Built a Qdrant hybrid search engine combining `all-MiniLM-L6-v2` dense embeddings, BM25 sparse vectors with Reciprocal Rank Fusion (RRF), and reranking, improving 60-question benchmark Hit@5 from `90.0%` to `95.0%` and MRR from `0.7028` to `0.8228`.
- **Agentic Orchestration & Citation UI:** Implemented stateful LangGraph workflows (`qa`, `summarize`, `extract`, `compare`) with context grading, query-rewrite retry, `"I don't know"` grounding, and a 3-pane Next.js UI with an interactive page-level citation viewer.
- **Evaluation & CI/CD:** Built a 60-pair multimodal benchmark and RAGAS evaluation suite (`1.0000` faithfulness, `0.9167` context precision on 10-sample Gemini judge runs), containerized with Docker Compose and validated via GitHub Actions CI.
