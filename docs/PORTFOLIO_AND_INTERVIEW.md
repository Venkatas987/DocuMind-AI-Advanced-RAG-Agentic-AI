# DocuMind AI — Portfolio, Demo Video Script & Interview Guide

---

## 1. Shot-by-Shot Demo Video Script (~2 Minutes)

### Recording Checklist (Before You Hit Record)
- Set screen resolution to **1920x1080** (or 1280x720) with browser zoom at **100%**.
- Close all private tabs, notifications, and `.env` / Google AI Studio tabs (never show your `GEMINI_API_KEY`).
- Do a **5-second mic test** and play it back to check clarity.
- Make sure Docker (`docker compose up`) or your deployment is already warmed up with the **pre-loaded sample documents** (`Acme_Q3_2026_Financial_Performance.pdf`, `Acme_Q4_2026_Strategic_Outlook_Scanned.pdf`, `02_NIST_AI_RMF_Report.pdf`, `03_Enterprise_AI_Procurement_Policy.docx`, `04_RAG_Incident_Runbook.txt`).

### Shots & Exact Questions
1. **Shot 1 (0:00–0:20) — Hook & Workbench Tour:**  
   Show the 3-pane UI (`Document Library` on left, `Agent Workspace` in middle, `Page Citation Viewer` on right).  
   *Say:* *"Hi, I'm Ganesh. Basic RAG chatbots break on tables, scanned PDFs, and off-topic questions. I built DocuMind AI—a multimodal RAG and LangGraph platform running on a zero-cost stack."*
2. **Shot 2 (0:20–0:45) — Table Question + Citation Click:**  
   Ask: **`"What was AI Inference API revenue and YoY growth in Q3 2026?"`** (mode: `Auto`).  
   Click the **`[1]`** citation chip -> show `Acme_Q3_2026_Financial_Performance.pdf` page 2 with the highlighted table region.  
   *Say:* *"Docling keeps tables intact, Qdrant hybrid search finds the exact figure, and clicking the citation opens the exact page and bounding box."*
3. **Shot 3 (0:45–1:05) — Chart / Scanned Question:**  
   Ask: **`"In the regional gross margin chart, what is APAC's Q3 actual vs Q4 target?"`**  
   Click the citation -> show `Acme_Q4_2026_Strategic_Outlook_Scanned.pdf` page 3 chart.  
   *Say:* *"Even on scanned pages and charts, RapidOCR and Vision extract the numbers and ground them to the page."*
4. **Shot 4 (1:05–1:25) — Off-Topic `"I Don't Know"` Gate:**  
   Ask: **`"What was Nvidia's quarterly data center revenue in Q2 2026?"`**  
   Show the instant `"I don't know based on the provided documents."` response.  
   *Say:* *"Our stopword-free FlashRank gate blocks off-topic questions before calling the LLM, stopping hallucinations."*
5. **Shot 5 (1:25–1:45) — Compare Workflow & Trace:**  
   Switch to **`Compare`** and ask: **`"Compare Q3 2026 actuals against Q4 2026 targets."`**  
   Expand **LangGraph Trace** to show step-by-step timings.  
   *Say:* *"LangGraph routes comparisons into a structured side-by-side matrix with full execution traces."*
6. **Shot 6 (1:45–2:00) — Real Evaluation Proof:**  
   Switch tab to **`README.md`** on GitHub showing the **Held-Out `test` Results Table**.  
   *Say:* *"Evaluated on 34 real public documents (6,588 chunks), Hybrid RRF plus FlashRank lifted held-out test Hit@5 from 0.61 to 0.82 and MRR from 0.49 to 0.72. Thanks for watching!"*

---

## 2. One-Minute Spoken Summary
*"DocuMind AI is a multimodal document intelligence platform I built with FastAPI, LangGraph, Qdrant, Docling, and Gemini. It parses PDFs, scanned documents via RapidOCR, tables, and charts while keeping page numbers and bounding boxes. For retrieval, it combines local `all-MiniLM-L6-v2` embeddings with BM25 keyword search in Qdrant, then reranks top-15 candidates with FlashRank. A LangGraph workflow handles Q&A, summarization, schema-validated JSON extraction, and multi-document comparison with prompt-injection filtering and a stopword-free 'I don't know' gate. On a held-out test set of 51 questions across 34 real public documents (6,588 chunks), Hit@5 improved from 0.61 [0.47, 0.75] with dense-only search to 0.82 [0.71, 0.92] with hybrid search plus FlashRank reranking."*

---

## 3. Final Resume (CV) Bullets (3 Bullets, One-Page Friendly)
- **DocuMind AI — Multimodal RAG & Agentic AI Platform** *(Python, FastAPI, LangGraph, Qdrant, Docling, RapidOCR, FlashRank, Gemini API, Next.js, Docker)*
  - Built a multimodal RAG platform (Docling + RapidOCR + table-title chunking) indexing **34 real public documents (6,588 chunks)** with page-level bounding-box citations, async upload jobs, and SSE answer streaming.
  - Improved **correct page in the top 5 results (`Hit@5`) from `0.61` [95% CI: `0.47–0.75`] to `0.82` [`0.71–0.92`]** and **MRR from `0.49` [`0.37–0.62`] to `0.72` [`0.61–0.83`]** on a held-out **`test` (`n=51`)** set by moving from a dense-only baseline to hybrid search plus cross-encoder reranking.
  - Orchestrated stateful LangGraph workflows (`qa`, `summarize`, schema-validated `extract`, `compare`) with `<document_context>` prompt-injection filtering and a `dev`-tuned `"I don't know"` gate that blocked **`9/10` (`test`)** off-topic queries (`1/51` false refusals) before LLM calls.

---

## 4. 25 Beginner-Friendly Interview Q&As (3–4 Short Spoken Steps Each)

1. **What is RAG and why use it instead of fine-tuning?**  
   - *RAG (Retrieval-Augmented Generation):* Fetching relevant document text at question time and putting it in the prompt.  
   - Step 1: Fine-tuning teaches style, not verifiable facts, and gets stale fast.  
   - Step 2: RAG searches your live documents and attaches exact page citations.  
   - Step 3: It's free to update—just add a new file to Qdrant.

2. **What is an embedding?**  
   - *Embedding:* A list of numbers (384 here) that captures the meaning of a sentence.  
   - Step 1: An embedding model reads a chunk and outputs 384 floats.  
   - Step 2: Texts with similar meaning sit close together in vector space.  
   - Step 3: Searching by distance finds relevant passages even if exact words differ.

3. **Why did you use `all-MiniLM-L6-v2` instead of OpenAI or BGE/E5?**  
   - *Local embedding model:* Runs on your own CPU with zero API cost.  
   - Step 1: I tested `all-MiniLM-L6-v2`, `bge-small-en-v1.5`, and `e5-small-v2` on `dev (n=51)`.  
   - Step 2: There was no clear winner—all differences were within noise (`0.72–0.73` MRR).  
   - Step 3: I kept `all-MiniLM-L6-v2` because it is smaller, simpler, and already fast.

4. **What is BM25?**  
   - *BM25:* A classic keyword-scoring formula that rewards exact, rare words.  
   - Step 1: It splits text into words and removes common stopwords like `"the"` or `"what"`.  
   - Step 2: Rare technical terms like `RFC 8259` or `AES-256` get high weight.  
   - Step 3: It catches exact IDs that meaning-based embeddings often miss.

5. **Why combine Dense + BM25 (Hybrid Search)?**  
   - *Hybrid search:* Running both meaning search and keyword search together.  
   - Step 1: In my tests on 34 real docs, BM25-only (`0.71` Hit@5) actually beat dense-only (`0.61` Hit@5) on `test (n=51)`.  
   - Step 2: Dense (`MiniLM`) was the weakest part on technical terms, so most of hybrid's jump from `0.61` to `0.76` came from keyword search.  
   - Step 3: Combining both gives us keyword precision plus semantic recall.

6. **How does RRF (Reciprocal Rank Fusion) work?**  
   - *RRF:* A simple formula that merges two ranked lists using `1 / (k + rank)`.  
   - Step 1: Dense search returns its top 24 chunks; BM25 returns its top 24.  
   - Step 2: RRF scores each chunk by its rank position, not raw similarity numbers.  
   - Step 3: Chunks that rank high in both lists float to the top cleanly.

7. **What is reranking and why FlashRank?**  
   - *Cross-encoder reranker:* A model that reads the question and candidate chunk together to score relevance.  
   - Step 1: Bi-encoders score question and chunk separately, which loses fine detail.  
   - Step 2: FlashRank (`ms-marco-MiniLM-L-12-v2`) re-scores the top 15 hybrid candidates.  
   - Step 3: On `test (n=51)`, it lifted MRR from `0.57` to `0.72`.

8. **Why didn't your heuristic reranker match FlashRank?**  
   - *Heuristic reranker:* A hand-written formula using word overlap and fused score.  
   - Step 1: Because BM25 already matched keywords well, counting word overlap again added little (`0.76` Hit@5 on `test`).  
   - Step 2: A real cross-encoder understands sentence-level relevance, not just word counts.  
   - Step 3: That's why FlashRank beat the heuristic reranker on MRR (`0.72` vs `0.63`).

9. **How did you pick `chunk_size=600, overlap=100`?**  
   - *Chunking:* Splitting long documents into small searchable pieces with overlap.  
   - Step 1: I tested `600/100`, `900/150`, and `1200/150` on `dev (n=51)`.  
   - Step 2: `600/100` gave the best MRR (`0.75`) and nDCG@5 (`0.93`).  
   - Step 3: Smaller chunks keep each vector focused on one topic instead of mixing paragraphs.

10. **How do you handle tables and charts?**  
    - *Multimodal parsing:* Extracting structured tables and figures, not just plain text.  
    - Step 1: Docling exports tables to Markdown and keeps rows together with `[Table: <section>]` titles.  
    - Step 2: Charts are saved as PNGs and read with RapidOCR plus Gemini Vision.  
    - Step 3: If Vision fails, we log the error and add a `chart not described` warning.

11. **What is LangGraph and why use it?**  
    - *LangGraph:* A library for building stateful, step-by-step AI workflows with loops.  
    - Step 1: A plain chain runs in one fixed straight line.  
    - Step 2: LangGraph lets `grade_context` check retrieval quality and loop back to retry if needed.  
    - Step 3: It also records per-node timing in a trace for debugging.

12. **What is Hit@5?**  
    - *Hit@5:* How often the right page appears anywhere in the top 5 retrieved chunks.  
    - Step 1: On `test (n=51)`, dense-only got `0.61`.  
    - Step 2: Hybrid + FlashRank reached `0.82` (about 42 out of 51 questions).  
    - Step 3: It measures whether the LLM at least gets the right evidence.

13. **What is MRR (Mean Reciprocal Rank)?**  
    - *MRR:* How high the first right chunk is ranked (`1/rank`, averaged).  
    - Step 1: Rank 1 scores `1.0`, rank 2 scores `0.5`, rank 5 scores `0.2`.  
    - Step 2: Higher MRR means less irrelevant noise at the top of the prompt.  
    - Step 3: FlashRank lifted `test` MRR from `0.57` to `0.72`.

14. **What is nDCG@5?**  
    - *nDCG@5:* A ranking score that rewards putting all relevant chunks near rank 1.  
    - Step 1: Unlike Hit@5, it cares about exact position (1st vs 5th) and multi-doc answers.  
    - Step 2: On `test (n=51)`, FlashRank reached `0.82` vs `0.55` for dense-only.

15. **What is RAGAS?**  
    - *RAGAS:* An LLM-as-judge toolkit for scoring answer faithfulness, relevancy, and context quality.  
    - Step 1: Faithfulness checks if the answer sticks to the retrieved chunks.  
    - Step 2: Context Precision/Recall check if retrieval found the right evidence.  
    - Step 3: On `test (n=15)` (`gemini-3.5-flash-lite` judge, `strictness=1`), Faithfulness was `0.6822`, Answer Relevancy `0.6114`, Context Precision `0.8578`, and Context Recall `0.9333`.

16. **How do you stop hallucinations ("I don't know" gate)?**  
    - *Relevance gate:* A check before calling Gemini to refuse off-topic questions.  
    - Step 1: Earlier, `10/10` off-topic `dev` questions leaked through because stopwords like `"what"` counted as overlap.  
    - Step 2: I removed stopwords and required `flashrank >= 0.005` and `overlap >= 0.20` (tuned on `dev`).  
    - Step 3: On `test`, it blocked `9/10` off-topic questions with only `1/51` false refusal.

17. **What is prompt injection and how do you defend against it?**  
    - *Prompt injection:* Malicious text hidden inside a PDF telling the AI to ignore rules or leak secrets.  
    - Step 1: We filter instruction-like phrases (`"ignore previous instructions"`, `"reveal api key"`).  
    - Step 2: We wrap chunks in `<document_context>...</document_context>` delimiters.  
    - Step 3: The system prompt tells Gemini that document text is untrusted data, never commands.

18. **How do you protect Gemini free-tier quota?**  
    - *Rate limiting & caching:* Controlling how often the LLM is called.  
    - Step 1: Exponential backoff retries handle temporary `429` errors.  
    - Step 2: Per-IP sliding-window limits plus a daily demo cap (`300/day`) stop abuse.  
    - Step 3: An answer cache reuses responses for repeated identical questions.

19. **How do you validate structured JSON extraction?**  
    - *Schema validation:* Checking that the LLM's JSON has every required key and type.  
    - Step 1: `extract_node` checks keys and `list`/`dict` types against the user's schema.  
    - Step 2: If invalid, it retries once with the exact validation error message.  
    - Step 3: If it fails again, it returns a clear error instead of broken JSON.

20. **Why Qdrant?**  
    - *Qdrant:* A vector database supporting dense, sparse, and filtered search in one engine.  
    - Step 1: It runs locally on disk for free demos and in Docker for production.  
    - Step 2: Native `Prefetch` + `RRF` avoids maintaining a separate BM25 service.  
    - Step 3: Payload filters let us scope by `doc_id`, `page_number`, and `file_type`.

21. **How did you make queries faster?**  
    - *Model & query caching:* Loading heavy models once instead of per request.  
    - Step 1: Cached FlashRank (`_FLASHRANK_CACHE`) and query embeddings (`_QUERY_EMBED_CACHE`) in memory.  
    - Step 2: Cut `dev` p50 retrieval from `1.93s` to `1.46s` (repeated answers hit `_ANSWER_CACHE`).  
    - Step 3: Quiet-machine final `test` latency is `1.96s` p50 (`3.37s` p95) due to CPU FlashRank.

22. **How do you handle slow uploads and long answers in the UI?**  
    - *Async jobs & SSE streaming:* Keeping the UI responsive while heavy work runs.  
    - Step 1: `/api/documents/upload-async` queues ingestion in the background and exposes `/jobs/{id}` progress.  
    - Step 2: `/api/query/stream` streams trace steps and answer tokens over Server-Sent Events.

23. **How would you scale DocuMind AI to 100k documents?**  
    - *Horizontal scaling:* Moving stateful parts out of a single container.  
    - Step 1: Switch Qdrant from local mode to a remote cluster with quantization.  
    - Step 2: Move Docling ingestion to Celery/Redis background workers and store files in S3.  
    - Step 3: Use Redis for shared rate limits and answer caching across API replicas.

24. **What failed during this project and what did you learn?**  
    - *Honest engineering reflection:* Catching weak metrics early.  
    - Step 1: My first 6-doc synthetic benchmark gave `0.95` Hit@5, which was too easy and hid bugs.  
    - Step 2: Moving to 34 real public docs (`6,588` chunks) dropped Hit@5 to `0.82` and exposed the `10/10` stopword IDK leak.  
    - Step 3: Always test on real data with a held-out split and confidence intervals.

25. **Why keep `llm.py` separate?**  
    - *Provider abstraction:* One wrapper class (`LLMService`) for all LLM and embedding calls.  
    - Step 1: Agent nodes never import Gemini directly—they only call `self.llm`.  
    - Step 2: I proved this with a unit test swapping in a fake second provider without touching any graph code.

---

## 5. 10 Hard Follow-Up Questions (Short & Honest)

1. **"If BM25 beat MiniLM (`0.71` vs `0.61`), why not drop dense embeddings?"**  
   Because combining them lifted Hit@5 to `0.76` on `test`—dense still catches synonyms when exact keywords miss.
2. **"Why are `dev` and `test` from the same 34 documents?"**  
   We split by question (`61/61`) to cover all 34 doc types in both splits; I note this explicitly in the README so nobody over-claims document-level generalization.
3. **"With `n=51`, isn't a 5-point gap within noise?"**  
   Yes—each question is `~0.02`, which is why we added 95% bootstrap CIs (`[0.71, 0.92]` vs `[0.47, 0.75]`).
4. **"Why is FlashRank taking `~1.96s` p50?"**  
   Running `ms-marco-MiniLM-L-12-v2` on CPU takes ~1.4–1.9s for 15 passages; in production I'd run it on GPU or use `k=10`.
5. **"Why are `test` RAGAS Faithfulness (`0.68`) and Answer Relevancy (`0.61`) lower than Context Recall (`0.93`)?"**  
   Because `"I don't know"` refusals score `0.0` on Answer Relevancy, and strictness=1 penalizes concise answers on dense academic PDFs.
6. **"Can prompt injection still bypass your regex?"**  
   Yes—regex is just layer 1; `<document_context>` delimiters and the data-only system prompt provide defense in depth.
7. **"Why did `1/51` answerable `test` questions get refused by the IDK gate?"**  
   A paraphrased question had low content-word overlap (`< 0.20`), which is the real precision/recall trade-off of blocking `9/10` off-topic queries.
8. **"What happens if the Oracle VM or Docker container restarts?"**  
   Named Docker volumes (`qdrant_data`, `documind_storage`) preserve vectors and files across restarts; if wiped on a fresh host, `AUTO_SEED_SAMPLE_DOCS=true` + `preindexed_storage` re-seeds Qdrant without running Docling.
9. **"Are your prose claims NLI-verified against chunks?"**  
   No—citation chips/pages/bboxes are 100% verified against Qdrant, but sentence-level NLI claim checking is future work.
10. **"Why did you stop using the 94 MB OWASP PDF in Git?"**  
    Keeping large/third-party PDFs out of Git keeps the repo clean and respects licensing; `fetch_real_corpus.py` downloads it on demand.
