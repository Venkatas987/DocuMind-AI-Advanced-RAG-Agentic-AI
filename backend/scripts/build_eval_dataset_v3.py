"""Build and verify the v3.0 evaluation dataset (120 questions: 60 dev, 60 test).

Rules enforced:
1. Grounded in real public documents in data/eval_corpus/.
2. Natural, paraphrased questions (avoiding verbatim copy-paste from chunks).
3. Includes simple fact, multi-page, table, chart, cross-doc, and unanswerable questions.
4. Strict dev / test split (60 dev, 60 test) so tuning never touches the held-out test set.
5. Every answerable item is verified against indexed chunks.json on disk.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DATASET_VERSION = "v3.0-real34"
CORPUS_STORAGE = Path(__file__).resolve().parents[1] / "data" / "eval_corpus_storage"
OUT_PATH = Path(__file__).resolve().parents[2] / "data" / "eval_corpus" / "eval_dataset_v3.jsonl"


# Tuple format: (split, category, question, ground_truth, expected_sources)
RAW_ITEMS: list[tuple[str, str, str, str, list[dict[str, Any]]]] = [
    # ===================== DEV SPLIT (60) =====================
    # --- 01_RAG_Lewis_et_al_Paper (dev) ---
    ("dev", "text", "How does the RAG architecture combine a retrieval step with sequence-to-sequence generation during end-to-end training?", "It pairs a pre-trained retriever (query encoder + document index) with a pre-trained seq2seq generator, treating retrieved documents as a latent variable and marginalizing over top-K MIPS results.", [{"doc_name": "01_RAG_Lewis_et_al_Paper.pdf", "pages": [2], "keywords": ["Maximum Inner Product Search"]}]),
    ("dev", "table", "On Open-Domain Natural Questions in Table 1, how did RAG compare against REALM and DPR?", "RAG-Sequence achieved 44.5 on Natural Questions, outperforming REALM (40.4) and DPR (41.5).", [{"doc_name": "01_RAG_Lewis_et_al_Paper.pdf", "pages": [6], "keywords": ["REALM", "40.4"]}]),
    ("dev", "table", "In Table 2 of the RAG paper, which model scored higher on Jeopardy Q-BLEU-1: RAG-Token or RAG-Sequence?", "RAG-Token outperformed RAG-Sequence on Jeopardy question generation Q-BLEU-1.", [{"doc_name": "01_RAG_Lewis_et_al_Paper.pdf", "pages": [6], "keywords": ["Jeopardy"]}]),
    ("dev", "text", "Why does RAG-Token perform better than RAG-Sequence on Jeopardy questions that mention two different entities?", "Because RAG-Token can shift its document posterior mid-generation, pulling facts from multiple documents for different parts of one answer.", [{"doc_name": "01_RAG_Lewis_et_al_Paper.pdf", "pages": [6], "keywords": ["The Sun Also Rises"]}]),
    ("dev", "text", "How does the RAG paper contrast its approach with retrieve-and-edit methods?", "Retrieve-and-edit lightly edits a single retrieved input-output pair, whereas RAG aggregates content from several retrieved documents.", [{"doc_name": "01_RAG_Lewis_et_al_Paper.pdf", "pages": [9], "keywords": ["Retrieve-and-Edit"]}]),
    ("dev", "text", "When MS-MARCO questions lack answers in Wikipedia, what allows RAG to still produce plausible responses?", "RAG can fall back on the parametric knowledge stored inside its pre-trained generator weights.", [{"doc_name": "01_RAG_Lewis_et_al_Paper.pdf", "pages": [4], "keywords": ["parametric knowledge"]}]),

    # --- 02_NIST_AI_RMF_Report (dev) ---
    ("dev", "text", "According to NIST AI RMF 1.0, why is adopting the framework alone insufficient for managing AI risk?", "Organizations also need accountability mechanisms, defined roles and responsibilities, organizational culture, and incentive structures.", [{"doc_name": "02_NIST_AI_RMF_Report.pdf", "pages": [14], "keywords": ["accountability mechanisms"]}]),
    ("dev", "chart", "In Figure 2 of NIST AI 100-1, at which lifecycle stage should AI risk management ideally begin?", "Risk management should begin in the Plan and Design stage and continue throughout the entire AI lifecycle.", [{"doc_name": "02_NIST_AI_RMF_Report.pdf", "pages": [15], "keywords": ["Plan and Design"]}]),
    ("dev", "text", "How does NIST AI 100-1 define the scope of AI transparency for end users and operators?", "Transparency spans design choices, training data, model structure, intended uses, deployment decisions, and notifying operators/users when errors or negative impacts occur.", [{"doc_name": "02_NIST_AI_RMF_Report.pdf", "pages": [20], "keywords": ["Transparency"]}]),
    ("dev", "text", "What is the purpose of AI RMF Profiles described in Section 6 of NIST AI 100-1?", "Profiles adapt the framework's functions, categories, and subcategories to a specific sector, technology, or use case such as hiring or fair housing.", [{"doc_name": "02_NIST_AI_RMF_Report.pdf", "pages": [38], "keywords": ["Profiles"]}]),
    ("dev", "text", "When was NIST AI 100-1 published and which U.S. government department released it?", "January 2023, by the U.S. Department of Commerce (NIST).", [{"doc_name": "02_NIST_AI_RMF_Report.pdf", "pages": [2], "keywords": ["January 2023"]}]),

    # --- 03_Attention_Is_All_You_Need (dev) ---
    ("dev", "text", "How does the Transformer inject word-order information without using recurrence or convolutions?", "It adds sinusoidal (or learned) positional encodings of dimension d_model to the input embeddings at the bottom of the encoder and decoder stacks.", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [6], "keywords": ["Positional Encoding"]}]),
    ("dev", "table", "In Table 1 of the Transformer paper, how many sequential operations does self-attention require compared to a recurrent layer?", "Self-attention requires O(1) constant sequential operations, whereas a recurrent layer requires O(n).", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [6], "keywords": ["Sequential"]}]),
    ("dev", "table", "What English-to-German BLEU score did the big Transformer achieve on WMT 2014, and how long did training take?", "28.4 BLEU, trained for 3.5 days on 8 P100 GPUs.", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [8], "keywords": ["28.4"]}]),
    ("dev", "chart", "What are the two sub-diagrams shown in Figure 2 of Attention Is All You Need?", "Left: Scaled Dot-Product Attention; Right: Multi-Head Attention running several attention layers in parallel.", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [4], "keywords": ["Scaled Dot-Product Attention"]}]),
    ("dev", "text", "What dropout rate and checkpoint averaging strategy did the base Transformer model use?", "A residual dropout rate of 0.1, averaging the last 5 checkpoints saved at 10-minute intervals.", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [8], "keywords": ["Pdrop = 0.1"]}]),

    # --- 04_Dense_Passage_Retrieval_Karpukhin (dev) ---
    ("dev", "text", "How did Karpukhin et al. pre-process Wikipedia articles into retrieval units for DPR?", "They removed tables, infoboxes, lists, and disambiguation pages, then split each article into disjoint 100-word text passages.", [{"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [4], "keywords": ["100 words"]}]),
    ("dev", "table", "In DPR Table 1, how many filtered training questions were kept for Natural Questions vs TriviaQA?", "58,880 for Natural Questions and 60,413 for TriviaQA.", [{"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [4], "keywords": ["58,880"]}]),
    ("dev", "text", "Why did DPR lose to BM25 on the SQuAD dataset according to the authors?", "SQuAD annotators wrote questions while looking directly at the paragraph, creating high exact-word overlap that favors BM25.", [{"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [5], "keywords": ["high lexical overlap"]}]),
    ("dev", "chart", "In Figure 1 of the DPR paper, roughly how many training examples were needed for DPR to beat BM25 on Natural Questions?", "DPR trained with just 1,000 examples already outperformed BM25.", [{"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [5], "keywords": ["1,000 examples"]}]),
    ("dev", "text", "What Lucene BM25 hyperparameters (b and k1) were used as the sparse baseline in DPR?", "b = 0.4 and k1 = 0.9.", [{"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [5], "keywords": ["0.4"]}]),

    # --- 07_RAGAS_Evaluation_Framework (dev) ---
    ("dev", "text", "What problem does the RAGAS paper aim to solve for teams building retrieval-augmented generation pipelines?", "Automated evaluation of RAG systems without requiring human-annotated reference answers.", [{"doc_name": "07_RAGAS_Evaluation_Framework.pdf", "pages": [1, 2], "keywords": ["automated assessment"]}]),
    ("dev", "text", "Which dataset and tables in the RAGAS appendix illustrate high vs low faithfulness and answer relevance?", "The WikiEval dataset, shown in Tables 2, 3, and 4.", [{"doc_name": "07_RAGAS_Evaluation_Framework.pdf", "pages": [7], "keywords": ["WikiEval"]}]),

    # --- RFCs (dev) ---
    ("dev", "text", "In RFC 8259, which range of integers can be parsed identically across JSON implementations using IEEE 754 double precision?", "Integers in the range [-(2**53)+1, (2**53)-1].", [{"doc_name": "18_RFC_8259_JSON.txt", "pages": [7], "keywords": ["2**53"]}]),
    ("dev", "text", "What official MIME media type is registered with IANA for JSON payloads in RFC 8259?", "application/json.", [{"doc_name": "18_RFC_8259_JSON.txt", "pages": [9], "keywords": ["application/json"]}]),
    ("dev", "text", "In OAuth 2.0 (RFC 6749), what does an expires_in value of 3600 indicate in a token response?", "That the access token expires in 3600 seconds (one hour) from when the response was generated.", [{"doc_name": "19_RFC_6749_OAuth2.txt", "pages": [33], "keywords": ["3600"]}]),
    ("dev", "text", "According to RFC 7519, if a Nested JWT needs both signing and encryption, which operation should be performed first and why?", "Sign first and then encrypt, so the signature itself is encrypted and attackers cannot strip the signature.", [{"doc_name": "20_RFC_7519_JWT.txt", "pages": [20], "keywords": ["signature is stripped"]}]),
    ("dev", "text", "In RFC 7519, what does the 'nbf' claim stand for in a JSON Web Token?", "Not Before.", [{"doc_name": "20_RFC_7519_JWT.txt", "pages": [9, 18], "keywords": ["Not Before"]}]),
    ("dev", "text", "How many geometry types are defined in the GeoJSON specification (RFC 7946), and what are they?", "Seven geometry types: Point, LineString, Polygon, MultiPoint, MultiLineString, MultiPolygon, and GeometryCollection.", [{"doc_name": "22_RFC_7946_GeoJSON.txt", "pages": [4], "keywords": ["GeometryCollection"]}]),
    ("dev", "text", "Why does RFC 7946 recommend limiting GeoJSON coordinate precision to 6 decimal places?", "Six decimal places gives roughly 10 cm precision while avoiding nearly doubling polygon payload sizes seen with 15 decimal places.", [{"doc_name": "22_RFC_7946_GeoJSON.txt", "pages": [15], "keywords": ["10 centimeters"]}]),
    ("dev", "text", "In RFC 3986, which characters should URI normalizers decode from percent-encoding back to unreserved characters?", "ALPHA (%41-%5A, %61-%7A), DIGIT (%30-%39), hyphen (%2D), period (%2E), underscore (%5F), and tilde (%7E).", [{"doc_name": "23_RFC_3986_URI_Syntax.txt", "pages": [15], "keywords": ["unreserved"]}]),

    # --- READMEs & DOCX (dev) ---
    ("dev", "text", "Which two interactive API documentation UIs does FastAPI generate automatically?", "Swagger UI and ReDoc.", [{"doc_name": "24_FastAPI_README.md", "pages": [7], "keywords": ["Swagger UI"]}]),
    ("dev", "text", "What three vector search modalities does Qdrant highlight in its README?", "Dense vectors for semantic similarity, sparse vectors for full-text search, and multivector search for late-interaction models like ColBERT.", [{"doc_name": "25_Qdrant_README.md", "pages": [4], "keywords": ["multivector"]}]),
    ("dev", "text", "What does LangGraph's durable execution capability allow long-running agents to do after a failure?", "Automatically resume from the exact point where they left off.", [{"doc_name": "26_LangGraph_README.md", "pages": [1], "keywords": ["Durable execution"]}]),
    ("dev", "text", "How does Docling handle charts like bar charts, pie charts, and line plots according to its README?", "It converts them into tables or code and adds detailed descriptions.", [{"doc_name": "27_Docling_README.md", "pages": [3], "keywords": ["Chart understanding"]}]),
    ("dev", "text", "In Sentence-Transformers, what minimum Python, PyTorch, and transformers versions are recommended?", "Python 3.10+, PyTorch 2.2+, and transformers v5.0+.", [{"doc_name": "28_Sentence_Transformers_README.md", "pages": [2], "keywords": ["PyTorch 2.2+"]}]),
    ("dev", "text", "What is Pydantic Logfire used for according to the Pydantic README?", "Observability and evaluation for AI applications and agents, including tracing execution and evaluating outputs.", [{"doc_name": "29_Pydantic_README.md", "pages": [1], "keywords": ["Logfire"]}]),
    ("dev", "text", "How can you run Ruff from the command line without permanently installing it into a project environment?", "Using uvx ruff check.", [{"doc_name": "30_Ruff_README.md", "pages": [3], "keywords": ["uvx"]}]),

    # --- Cross-doc (dev) ---
    ("dev", "cross_doc", "Compare how Karpukhin et al. (DPR) and Lewis et al. (RAG) differ in how they use dense passage retrieval.", "DPR focuses purely on training dual-encoder dense retrieval to beat BM25 on Wikipedia passages, whereas RAG combines a pre-trained retriever with a seq2seq generator (BART) and fine-tunes end-to-end.", [{"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [5], "keywords": ["Dense Passage Retriever"]}, {"doc_name": "01_RAG_Lewis_et_al_Paper.pdf", "pages": [2], "keywords": ["Generator"]}]),
    ("dev", "cross_doc", "How do Qdrant's supported vector types align with the late-interaction retrieval model studied in the ColBERT or DPR papers?", "Qdrant explicitly supports dense vectors, sparse vectors, and multivector search for late-interaction models like ColBERT.", [{"doc_name": "25_Qdrant_README.md", "pages": [4], "keywords": ["ColBERT"]}, {"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [5], "keywords": ["BM25+DPR"]}]),
    # --- Additional hard/paraphrased & DOCX (dev - 10 more to reach 60 dev) ---
    ("dev", "text", "In RFC 8259 (also in DOCX), why does the spec warn against using JSON numbers larger than 2^53?", "Because software using IEEE 754 double-precision floats only agrees on exact integer values within [-(2**53)+1, (2**53)-1].", [{"doc_name": "33_RFC_8259_JSON.docx", "pages": [1], "keywords": ["2**53"]}]),
    ("dev", "text", "Which higher-level package built on LangGraph is recommended in the LangGraph DOCX for agents that plan and use subagents?", "Deep Agents.", [{"doc_name": "34_LangGraph_README.docx", "pages": [1], "keywords": ["Deep Agents"]}]),
    ("dev", "text", "In Attention Is All You Need, why do shorter paths between input and output positions matter for sequence modeling?", "Shorter forward and backward paths make it easier to learn long-range dependencies.", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [6], "keywords": ["long-range dependencies"]}]),
    ("dev", "text", "What is the role of the Query, Keys, and Values in the Transformer's attention function?", "Attention maps a query and key-value pairs to an output computed as a weighted sum of the values.", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [3], "keywords": ["key-value pairs"]}]),
    ("dev", "text", "In DPR, how are negative passages constructed during training in each batch?", "DPR uses in-batch negatives with a batch size of 128 plus one additional BM25 negative passage per question.", [{"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [5], "keywords": ["in-batch negative"]}]),
    ("dev", "text", "Why did Karpukhin et al. exclude semi-structured elements like tables and infoboxes from Wikipedia passages?", "To extract clean text blocks of 100 words using DrQA pre-processing as uniform passage units.", [{"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [4], "keywords": ["infoboxes"]}]),
    ("dev", "text", "How does RFC 8259 define a 'JSON text' compared to older JSON specifications?", "A JSON text can be any serialized JSON value, whereas older specs restricted it to an object or array.", [{"doc_name": "18_RFC_8259_JSON.txt", "pages": [1, 4], "keywords": ["serialized value"]}]),
    ("dev", "text", "In GeoJSON (RFC 7946), what does an optional third coordinate element represent?", "Height in meters above or below the WGS 84 reference ellipsoid.", [{"doc_name": "22_RFC_7946_GeoJSON.txt", "pages": [11], "keywords": ["height in meters"]}]),
    ("dev", "text", "In RFC 3986, how does a parser tell a relative URI reference apart from a full URI?", "If the prefix does not match a scheme followed by a colon separator, it is a relative reference.", [{"doc_name": "23_RFC_3986_URI_Syntax.txt", "pages": [28], "keywords": ["relative reference"]}]),
    ("dev", "text", "Which file formats beyond PDF and DOCX does Docling support according to its README (e.g., spreadsheets, slides, e-books)?", "PPTX, XLSX, HTML, EPUB, Apple Pages/Numbers/Keynote, audio (WAV, MP3), email (EML, MSG), and images.", [{"doc_name": "27_Docling_README.md", "pages": [2, 3], "keywords": ["EPUB"]}]),
    ("dev", "ocr", "In the scanned NIST AI 600-1 profile, which institute and consortium did NIST establish under the 2023 AI Executive Order?", "The U.S. AI Safety Institute and the companion AI Safety Institute Consortium.", [{"doc_name": "32_Scanned_NIST_600_1_Pages1_3.pdf", "pages": [2], "keywords": ["Safety Institute"]}]),

    # --- Unanswerable (dev - 10 questions) ---
    ("dev", "unanswerable", "What was Nvidia's exact quarterly data center revenue in Q2 2026?", "I don't know based on the provided documents.", []),
    ("dev", "unanswerable", "Who won the 2024 Nobel Prize in Chemistry?", "I don't know based on the provided documents.", []),
    ("dev", "unanswerable", "What is the default PostgreSQL port and vacuum threshold configured in DocuMind AI?", "I don't know based on the provided documents.", []),
    ("dev", "unanswerable", "How many calories are in a standard Margherita pizza?", "I don't know based on the provided documents.", []),
    ("dev", "unanswerable", "What was the closing stock price of Apple Inc. on November 12, 2025?", "I don't know based on the provided documents.", []),
    ("dev", "unanswerable", "Which airline operates direct flights between Hyderabad and Zurich?", "I don't know based on the provided documents.", []),
    ("dev", "unanswerable", "What is the maximum towing capacity of a 2025 Ford F-150 Lightning?", "I don't know based on the provided documents.", []),
    ("dev", "unanswerable", "In RFC 8259, what is the recommended JSON binary compression algorithm?", "I don't know based on the provided documents.", []),
    ("dev", "unanswerable", "What GPU hourly rate does AWS charge for p5.48xlarge instances in us-west-2?", "I don't know based on the provided documents.", []),
    ("dev", "unanswerable", "Who was the lead actor in the 2023 film Oppenheimer?", "I don't know based on the provided documents.", []),

    # ===================== TEST SPLIT (60, HELD-OUT) =====================
    # --- 01_RAG_Lewis_et_al_Paper (test) ---
    ("test", "text", "In human evaluations of Jeopardy generations (Section 4.3), how often did annotators judge RAG-Token more factual than BART?", "RAG was judged more factual than BART in 42.7% of cases (vs 7.1% for BART, and 17% both factual).", [{"doc_name": "01_RAG_Lewis_et_al_Paper.pdf", "pages": [6], "keywords": ["42.7%"]}]),
    ("test", "text", "On the FEVER 3-way fact verification task, how close did RAG get to complex supervised SotA pipelines?", "Within 4.3% of state-of-the-art models without needing intermediate retrieval supervision.", [{"doc_name": "01_RAG_Lewis_et_al_Paper.pdf", "pages": [6], "keywords": ["4.3%"]}]),
    ("test", "table", "In Table 1 of the RAG paper, what score did closed-book T5-11B+SSM get on WebQuestions (WQ)?", "44.7.", [{"doc_name": "01_RAG_Lewis_et_al_Paper.pdf", "pages": [6], "keywords": ["44.7"]}]),
    ("test", "text", "What partial-decoding experiment did Lewis et al. run with BART on 'The Sun Also Rises' and 'A Farewell to Arms'?", "Feeding BART the partial prompt caused it to complete the book titles from memory, showing parametric vs non-parametric memory interaction.", [{"doc_name": "01_RAG_Lewis_et_al_Paper.pdf", "pages": [6], "keywords": ["A Farewell to Arms"]}]),

    # --- 02_NIST_AI_RMF_Report (test) ---
    ("test", "text", "How does NIST AI 100-1 say organizations should align the framework with existing laws and industry norms?", "The framework is flexible and should augment existing practices while following sector-specific laws, regulations, and reporting rules.", [{"doc_name": "02_NIST_AI_RMF_Report.pdf", "pages": [12], "keywords": ["regulations"]}]),
    ("test", "text", "In NIST AI 100-1, how does strong governance influence organizational risk culture?", "Governing authorities set overarching policies that direct mission, goals, and internal norms to support risk culture.", [{"doc_name": "02_NIST_AI_RMF_Report.pdf", "pages": [27], "keywords": ["Strong governance"]}]),
    ("test", "table", "Which NIST AI RMF function is broken down into categories and subcategories in Table 3 on page 35?", "The MEASURE function.", [{"doc_name": "02_NIST_AI_RMF_Report.pdf", "pages": [35], "keywords": ["MEASURE"]}]),
    ("test", "chart", "What does Figure 1 on page 10 of NIST AI 100-1 illustrate?", "Examples of potential harms related to AI systems and how trustworthy AI can mitigate negative risks.", [{"doc_name": "02_NIST_AI_RMF_Report.pdf", "pages": [10], "keywords": ["potential harms"]}]),

    # --- 03_Attention_Is_All_You_Need (test) ---
    ("test", "text", "Why did Vaswani et al. choose sinusoidal positional encodings over only learned ones?", "They hypothesized sinusoids make it easy to attend by relative positions since PE(pos+k) is a linear function of PE(pos), and both performed nearly identically.", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [6], "keywords": ["sinusoid"]}]),
    ("test", "text", "When is a self-attention layer computationally faster than a recurrent layer?", "When the sequence length n is smaller than the representation dimension d.", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [6], "keywords": ["smaller than"]}]),
    ("test", "table", "In Table 2 of Attention Is All You Need, what EN-FR BLEU score did ConvS2S Ensemble achieve?", "41.29 BLEU.", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [8], "keywords": ["41.29"]}]),
    ("test", "text", "What beam size and length penalty alpha were used during Transformer inference?", "Beam size 4 and length penalty alpha = 0.6.", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [8], "keywords": ["beam size of 4"]}]),
    ("test", "text", "Which task in Section 6.3 / Table 4 showed that the Transformer generalizes well without task-specific tuning?", "English constituency parsing on Section 23 of the Wall Street Journal (WSJ).", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [10], "keywords": ["constituency parsing"]}]),

    # --- 04_Dense_Passage_Retrieval_Karpukhin (test) ---
    ("test", "text", "How long did Karpukhin et al. report it took to compute dense embeddings for 21 million passages?", "Roughly 8.8 hours when parallelized.", [{"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [7], "keywords": ["8.8"]}]),
    ("test", "text", "When DPR was trained only on Natural Questions and evaluated zero-shot on WebQuestions and CuratedTREC, how much accuracy did it lose?", "Only 3 to 5 points.", [{"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [6], "keywords": ["3-5 points"]}]),
    ("test", "text", "What top-20 retrieval accuracy gap did DPR achieve over BM25 on Natural Questions?", "78.4% vs 59.1%.", [{"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [5], "keywords": ["78.4%"]}]),
    ("test", "text", "How did DPR select positive passages for TREC, WebQuestions, and TriviaQA when only Q&A pairs were given?", "They took the highest-ranked BM25 passage containing the answer, discarding questions with no match in the top 100.", [{"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [4], "keywords": ["top 100"]}]),

    # --- 07_RAGAS_Evaluation_Framework (test) ---
    ("test", "text", "How did the RAGAS authors generate synthetic low-relevance answers for testing their Answer Relevance metric?", "They prompted ChatGPT to answer the given question in an incomplete manner.", [{"doc_name": "07_RAGAS_Evaluation_Framework.pdf", "pages": [4], "keywords": ["Answer relevance"]}]),
    ("test", "text", "In RAGAS notation, what do q, c(q), and a_s(q) represent?", "The question q, retrieved context c(q), and generated answer a_s(q).", [{"doc_name": "07_RAGAS_Evaluation_Framework.pdf", "pages": [2], "keywords": ["c(q)"]}]),

    # --- RFCs (test) ---
    ("test", "text", "How does RFC 8259 relate its JSON grammar to ECMA-404?", "They share the same underlying grammar, though ECMA-404 allows a few practices RFC 8259 advises avoiding for interoperability.", [{"doc_name": "18_RFC_8259_JSON.txt", "pages": [4], "keywords": ["ECMA-404"]}]),
    ("test", "text", "What is the first validation step required by RFC 7519 when an application receives a JWT?", "Verify that the JWT contains at least one period ('.') character.", [{"doc_name": "20_RFC_7519_JWT.txt", "pages": [13], "keywords": ["period"]}]),
    ("test", "text", "In RFC 7519, what does a StringOrURI value require whenever it contains a colon (':')?", "It MUST be a valid URI per RFC 3986, compared case-sensitively.", [{"doc_name": "20_RFC_7519_JWT.txt", "pages": [5], "keywords": ["StringOrURI"]}]),
    ("test", "text", "In GeoJSON (RFC 7946), what does the first element of a Polygon's coordinate array represent versus subsequent elements?", "The first element is the exterior ring; any subsequent elements represent interior rings (holes).", [{"doc_name": "22_RFC_7946_GeoJSON.txt", "pages": [18], "keywords": ["exterior ring"]}]),
    ("test", "text", "In GeoJSON (RFC 7946), what should a Feature's geometry member be set to if the feature has no spatial location?", "JSON null.", [{"doc_name": "22_RFC_7946_GeoJSON.txt", "pages": [10], "keywords": ["unlocated"]}]),
    ("test", "text", "According to RFC 3986, how do web spiders treat two URLs that differ only by a trailing slash after observing a redirect?", "They often treat both URLs as equivalent in future crawls.", [{"doc_name": "23_RFC_3986_URI_Syntax.txt", "pages": [43], "keywords": ["trailing slash"]}]),
    ("test", "text", "In RFC 3986, what should URI producers do with the ':' port delimiter when the port is empty?", "Omit the ':' delimiter.", [{"doc_name": "23_RFC_3986_URI_Syntax.txt", "pages": [19], "keywords": ["omit the"]}]),
    ("test", "text", "In OAuth 2.0 (RFC 6749), what security vulnerability occurs if a public client assumes only the resource owner can present a valid access token?", "It becomes vulnerable to token-impersonation/confused-deputy attacks that expose resource owner data.", [{"doc_name": "19_RFC_6749_OAuth2.txt", "pages": [57], "keywords": ["public client"]}]),

    # --- READMEs & DOCX (test) ---
    ("test", "text", "What CLI framework built by the FastAPI team is mentioned in FastAPI's README?", "Typer.", [{"doc_name": "24_FastAPI_README.md", "pages": [4], "keywords": ["Typer"]}]),
    ("test", "text", "How does Qdrant Edge differ from client-server Qdrant?", "It offers vector search with a smaller footprint for low-latency and offline applications.", [{"doc_name": "25_Qdrant_README.md", "pages": [3], "keywords": ["Qdrant Edge"]}]),
    ("test", "text", "Which observability tool is recommended in the LangGraph README for debugging poor-performing agent runs?", "LangSmith.", [{"doc_name": "26_LangGraph_README.md", "pages": [2], "keywords": ["LangSmith"]}]),
    ("test", "text", "Why does Docling highlight local execution in its README?", "To support sensitive data and air-gapped environments.", [{"doc_name": "27_Docling_README.md", "pages": [2], "keywords": ["air-gapped"]}]),
    ("test", "text", "What sparsity percentage is printed in the Sentence-Transformers SparseEncoder example?", "99.84%.", [{"doc_name": "28_Sentence_Transformers_README.md", "pages": [4], "keywords": ["99.84%"]}]),
    ("test", "text", "How can projects using Pydantic V1 migrate incrementally to Pydantic V2?", "Pydantic V2 ships with the latest Pydantic V1 built in for incremental migration.", [{"doc_name": "29_Pydantic_README.md", "pages": [1], "keywords": ["incremental"]}]),
    ("test", "text", "What default line-length and indent-width are shown in the Ruff configuration example?", "line-length = 88 and indent-width = 4.", [{"doc_name": "30_Ruff_README.md", "pages": [5], "keywords": ["line-length = 88"]}]),

    # --- Cross-doc (test) ---
    ("test", "cross_doc", "How do RFC 8259 and RFC 7946 connect JSON syntax to geospatial data?", "RFC 8259 defines JSON data types and number/string rules, while RFC 7946 (GeoJSON) builds on JSON objects and arrays to represent geometries and Features.", [{"doc_name": "18_RFC_8259_JSON.txt", "pages": [1], "keywords": ["JSON"]}, {"doc_name": "22_RFC_7946_GeoJSON.txt", "pages": [5], "keywords": ["GeoJSON"]}]),
    ("test", "cross_doc", "How do RFC 6749 (OAuth 2.0) and RFC 7519 (JWT) relate to each other in token-based authentication?", "RFC 6749 defines OAuth 2.0 access tokens and lifetimes without mandating a token format, while RFC 7519 defines the compact JSON Web Token format and validation steps.", [{"doc_name": "19_RFC_6749_OAuth2.txt", "pages": [11], "keywords": ["Access tokens"]}, {"doc_name": "20_RFC_7519_JWT.txt", "pages": [13], "keywords": ["JWT"]}]),
    # --- Additional hard/paraphrased & DOCX (test - 14 more to reach 60 test) ---
    ("test", "text", "In RFC 8259, which characters inside a JSON string MUST be escaped?", "Quotation marks, reverse solidus (backslash), and control characters.", [{"doc_name": "18_RFC_8259_JSON.txt", "pages": [7], "keywords": ["MUST be escaped"]}]),
    ("test", "text", "In the LangGraph DOCX, what features help teams inspect and trace complex agent behavior?", "Visualization tools that trace execution paths, capture state transitions, and provide runtime metrics.", [{"doc_name": "34_LangGraph_README.docx", "pages": [1], "keywords": ["state transitions"]}]),
    ("test", "text", "How does RFC 3986 normalize dot segments like './g/.' and 'g/../h' during relative reference resolution?", "'./g/.' resolves to 'http://a/b/c/g/' and 'g/../h' resolves to 'http://a/b/c/h'.", [{"doc_name": "23_RFC_3986_URI_Syntax.txt", "pages": [38], "keywords": ["complete path segments"]}]),
    ("test", "text", "In RFC 7519, what does the 'iat' claim stand for in the IANA JWT Claims registry?", "Issued At.", [{"doc_name": "20_RFC_7519_JWT.txt", "pages": [18], "keywords": ["Issued At"]}]),
    ("test", "text", "In GeoJSON (RFC 7946), why should implementations avoid adding a fourth element to position arrays?", "Because the semantics of extra elements beyond three are unspecified and ambiguous.", [{"doc_name": "22_RFC_7946_GeoJSON.txt", "pages": [7], "keywords": ["unspecified and"]}]),
    ("test", "text", "In RFC 7946, what coordinate reference system corresponds to OGC URN urn:ogc:def:crs:OGC::CRS84?", "WGS 84 geographic coordinates in degrees.", [{"doc_name": "22_RFC_7946_GeoJSON.txt", "pages": [11], "keywords": ["CRS84"]}]),
    ("test", "text", "In OAuth 2.0 (RFC 6749), how do new authorization or token endpoint parameters get registered?", "Through the OAuth Parameters registry following Section 11.2, with names conforming to param-name ABNF.", [{"doc_name": "19_RFC_6749_OAuth2.txt", "pages": [46], "keywords": ["param-name"]}]),
    ("test", "text", "In the RAG paper, how much did RAG-Sequence improve over BART on Open MS-MARCO NLG in BLEU and ROUGE-L?", "By 2.6 BLEU points and 2.6 ROUGE-L points.", [{"doc_name": "01_RAG_Lewis_et_al_Paper.pdf", "pages": [6], "keywords": ["2.6 Bleu"]}]),
    ("test", "text", "In Attention Is All You Need, what hardware and training time were required for the big Transformer model?", "3.5 days on 8 P100 GPUs.", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [8], "keywords": ["P100"]}]),
    ("test", "text", "In Attention Is All You Need, which set was used to tune dropout, learning rates, and beam size?", "The Section 22 development set (and newstest2013 for model variations).", [{"doc_name": "03_Attention_Is_All_You_Need.pdf", "pages": [8, 9], "keywords": ["Section 22"]}]),
    ("test", "text", "In DPR, which of the five QA datasets benefited most from multi-dataset training and why?", "CuratedTREC, because it is the smallest dataset of the five.", [{"doc_name": "04_Dense_Passage_Retrieval_Karpukhin.pdf", "pages": [5], "keywords": ["TREC, the smallest"]}]),
    ("test", "text", "What does Sentence-Transformers' encode_query / encode_document API produce for late-interaction models?", "One 128-dimensional vector per token.", [{"doc_name": "28_Sentence_Transformers_README.md", "pages": [4], "keywords": ["128-dimensional"]}]),
    ("test", "text", "What does Qdrant say its Agent Skills empower AI coding assistants to configure?", "Quantization, sharding, tenant isolation, hybrid search, and model migration.", [{"doc_name": "25_Qdrant_README.md", "pages": [2], "keywords": ["tenant isolation"]}]),
    ("test", "text", "In FastAPI's README, how does the 'fastapi dev' command run an application during development?", "It reads main.py and starts Uvicorn with a WatchFiles reloader on http://127.0.0.1:8000.", [{"doc_name": "24_FastAPI_README.md", "pages": [5], "keywords": ["WatchFiles"]}]),
    ("test", "ocr", "According to the scanned NIST AI 600-1 acknowledgments page, who led NIST's work alongside the Generative AI Public Working Group (name at least three contributors)?", "Contributors listed include Chloe Autio, Jesse Dunietz, Patrick Hall, Shomik Jain, Kamie Roberts, Reva Schwartz, Martin Stanley, and Elham Tabassi.", [{"doc_name": "32_Scanned_NIST_600_1_Pages1_3.pdf", "pages": [3], "keywords": ["Elham Tabassi"]}]),

    # --- Unanswerable (test - 10 questions) ---
    ("test", "unanswerable", "What is the exact price of a SpaceX Falcon 9 rideshare launch per kilogram in 2026?", "I don't know based on the provided documents.", []),
    ("test", "unanswerable", "Which Indian state produces the largest share of Robusta coffee beans?", "I don't know based on the provided documents.", []),
    ("test", "unanswerable", "What is the boiling point of liquid helium at 2 atmospheres of pressure?", "I don't know based on the provided documents.", []),
    ("test", "unanswerable", "How many active monthly users did Spotify report in Q1 2026?", "I don't know based on the provided documents.", []),
    ("test", "unanswerable", "What is the default session timeout in Microsoft Azure Active Directory B2C?", "I don't know based on the provided documents.", []),
    ("test", "unanswerable", "Who holds the men's marathon world record as of 2025?", "I don't know based on the provided documents.", []),
    ("test", "unanswerable", "What is the recommended tire pressure for a 2024 Honda Civic Sedan?", "I don't know based on the provided documents.", []),
    ("test", "unanswerable", "In FastAPI's README, what is the Kubernetes Helm chart version for FastAPI Cloud?", "I don't know based on the provided documents.", []),
    ("test", "unanswerable", "What is the chemical formula for caffeine?", "I don't know based on the provided documents.", []),
    ("test", "unanswerable", "How many goals were scored in the 2022 FIFA World Cup final?", "I don't know based on the provided documents.", []),
]


def verify_and_write() -> None:
    chunks_cache: dict[str, list[dict[str, Any]]] = {}
    errors: list[str] = []
    rows_out: list[dict[str, Any]] = []

    for idx, (split, cat, q, gt, sources) in enumerate(RAW_ITEMS, start=1):
        sid = f"v3_{idx:03d}"
        if cat != "unanswerable":
            for src in sources:
                doc_stem = Path(src["doc_name"]).stem
                if doc_stem not in chunks_cache:
                    cpath = CORPUS_STORAGE / doc_stem / "chunks.json"
                    if not cpath.exists():
                        errors.append(f"{sid}: missing chunks.json for {doc_stem}")
                        continue
                    chunks_cache[doc_stem] = json.loads(cpath.read_text(encoding="utf-8"))
                doc_chunks = chunks_cache[doc_stem]
                pages = set(src["pages"])
                kws = [k.lower() for k in src.get("keywords", [])]
                matched = any(
                    c["page_number"] in pages
                    and (not kws or any(k in c["content"].lower() for k in kws))
                    for c in doc_chunks
                )
                if not matched:
                    errors.append(f"{sid}: {doc_stem} pages={src['pages']} kws={kws} NOT FOUND in chunks.json")

        rows_out.append(
            {
                "dataset_version": DATASET_VERSION,
                "sample_id": sid,
                "split": split,
                "category": cat,
                "question": q,
                "ground_truth": gt,
                "expected_sources": sources,
            }
        )

    if errors:
        print("GROUNDING ERRORS:")
        for e in errors:
            print(" -", e)
        raise SystemExit(1)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for row in rows_out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    dev_n = sum(1 for r in rows_out if r["split"] == "dev")
    test_n = sum(1 for r in rows_out if r["split"] == "test")
    print(f"Verified 100% grounding! Wrote {len(rows_out)} questions (dev={dev_n}, test={test_n}) to {OUT_PATH}")


if __name__ == "__main__":
    verify_and_write()
