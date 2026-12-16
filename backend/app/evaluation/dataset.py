import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

QuestionCategory = Literal["text", "table", "chart", "ocr", "cross_doc"]


@dataclass
class EvalSample:
    sample_id: str
    question: str
    ground_truth: str
    category: QuestionCategory
    expected_sources: list[dict[str, Any]]


Q3_DOC = "Acme_Q3_2026_Financial_Performance.pdf"
Q4_DOC = "Acme_Q4_2026_Strategic_Outlook_Scanned.pdf"
POLICY_DOC = "03_Enterprise_AI_Procurement_Policy.docx"
RUNBOOK_DOC = "04_RAG_Incident_Runbook.txt"
ADR_DOC = "05_Architecture_Decision_Record.md"
ONBOARD_DOC = "06_Customer_Onboarding_Checklist.docx"


def build_benchmark_dataset() -> list[EvalSample]:
    """Return 60 grounded question-reference pairs spanning text, tables, charts, OCR, and cross-doc."""
    raw_items: list[tuple[str, str, QuestionCategory, list[dict[str, Any]]]] = [
        # --- Q3 Page 1: Executive Summary & Milestones (Text) ---
        ("What was Acme Cloud Systems' total revenue in Q3 2026?", "$205.0 million, up 34.0% YoY from $153.0 million in Q3 2025.", "text", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["205.0"]}]),
        ("What was the Q3 2025 baseline revenue used for YoY comparison?", "$153.0 million.", "text", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["153.0"]}]),
        ("What Non-GAAP operating margin did Acme achieve in Q3 2026?", "21.4%.", "text", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["21.4%"]}]),
        ("What was Acme's Net Dollar Retention (NDR) in Q3 2026?", "124%.", "text", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["124%"]}]),
        ("How many enterprise customers spent over $100,000 ARR in Q3 2026?", "482 customers, up from 365 a year earlier.", "text", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["482"]}]),
        ("What was Q3 2026 free cash flow and FCF margin?", "$38.6 million, representing an 18.8% FCF margin.", "text", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["38.6", "18.8%"]}]),
        ("What was total full-time employee headcount at the end of Q3 2026?", "1,140 full-time employees.", "text", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["1,140"]}]),
        ("How much did Qdrant-backed hybrid retrieval connectors reduce customer RAG onboarding time?", "By 45%.", "text", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["45%"]}]),
        ("Which healthcare customer signed a 3-year $18.5 million expansion in Q3 2026?", "Meridian Health Group.", "text", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["Meridian Health Group"]}]),
        ("What platform availability did Acme maintain in Q3 2026 across its cloud regions?", "99.96% across US-East, US-West, and EU-Central.", "text", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["99.96%"]}]),

        # --- Q3 Page 2: Segment Table & Chart ---
        ("What was Cloud Platform revenue and ending ARR in Q3 2026?", "$96.0M in Q3 revenue and $388.0M ending ARR.", "table", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["Cloud Platform", "96.0"]}]),
        ("What was the YoY growth rate of AI Inference API in Q3 2026?", "+68.4% YoY.", "table", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["68.4%"]}]),
        ("Which operating segment had the highest gross margin in Q3 2026?", "Enterprise Support at 79.0% gross margin.", "table", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["Enterprise Support", "79.0%"]}]),
        ("What was Professional Services Q3 2026 revenue and gross margin?", "$18.0M revenue and 41.5% gross margin.", "table", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["Professional Services", "41.5%"]}]),
        ("What was total consolidated ending ARR in Q3 2026?", "$780.0M.", "table", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["780.0"]}]),
        ("What was the consolidated gross margin across all segments in Q3 2026?", "69.1%.", "table", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["69.1%"]}]),
        ("How much ARR did AI Inference API reach at the end of Q3 2026?", "$236.0M.", "table", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["236.0"]}]),
        ("What was Enterprise Support YoY growth and Q3 revenue?", "$33.0M revenue with +14.8% YoY growth.", "table", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["33.0", "14.8%"]}]),
        ("How did AI Inference API quarterly revenue progress from Q4 2025 to Q3 2026 in the chart?", "It grew from $24M in Q4 2025 to $31M in Q1 2026, $42M in Q2 2026, and $58M in Q3 2026.", "chart", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["24", "58"]}]),
        ("What was Cloud Platform quarterly revenue in Q1 2026 and Q2 2026 per the chart?", "$71M in Q1 2026 and $84M in Q2 2026.", "chart", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["71", "84"]}]),

        # --- Q3 Page 3: CapEx, R&D, Regional Mix, Risks ---
        ("How much were Q3 2026 capital expenditures and what did they focus on?", "$31.2 million, focused on NVMe storage clusters and regional edge caching nodes.", "text", [{"doc_name": Q3_DOC, "pages": [3], "keywords": ["31.2"]}]),
        ("What percentage of revenue and dollar amount went to R&D in Q3 2026?", "24.5% of revenue, or $50.2 million.", "text", [{"doc_name": Q3_DOC, "pages": [3], "keywords": ["24.5%", "50.2"]}]),
        ("What share of Q3 revenue came from North America and what was its gross margin?", "61% of revenue ($125.1 million) with a 71.5% gross margin.", "text", [{"doc_name": Q3_DOC, "pages": [3], "keywords": ["125.1", "71.5%"]}]),
        ("How much revenue did EMEA generate in Q3 2026?", "25% of revenue, or $51.2 million, with a 66.0% gross margin.", "text", [{"doc_name": Q3_DOC, "pages": [3], "keywords": ["51.2", "66.0%"]}]),
        ("What was APAC revenue contribution and gross margin in Q3 2026?", "14% of revenue ($28.7 million) with a 62.4% gross margin.", "text", [{"doc_name": Q3_DOC, "pages": [3], "keywords": ["28.7", "62.4%"]}]),
        ("What primary risk factors were highlighted in the Q3 2026 report?", "GPU supply allocation bottlenecks, EUR/USD FX volatility, and rising enterprise data-residency requirements.", "text", [{"doc_name": Q3_DOC, "pages": [3], "keywords": ["bottlenecks", "data-residency"]}]),

        # --- Q4 Page 1: Guidance & Target Table ---
        ("What is Acme's total consolidated revenue guidance range for Q4 2026?", "$224.0 million to $230.0 million, with a midpoint of $227.0 million (+36.5% YoY).", "text", [{"doc_name": Q4_DOC, "pages": [1], "keywords": ["224.0", "230.0"]}]),
        ("What Non-GAAP operating margin and ending ARR are forecasted for Q4 2026?", "22.8% operating margin and ending ARR surpassing $860.0 million.", "text", [{"doc_name": Q4_DOC, "pages": [1], "keywords": ["22.8%", "860.0"]}]),
        ("What is the Q4 2026 revenue target and catalyst for Cloud Platform?", "$103.5M (+36.0% YoY), driven by multi-region replication.", "table", [{"doc_name": Q4_DOC, "pages": [1], "keywords": ["103.5", "replication"]}]),
        ("What is the Q4 2026 target revenue and YoY growth for AI Inference API?", "$71.0M revenue target and +74.2% projected YoY growth.", "table", [{"doc_name": Q4_DOC, "pages": [1], "keywords": ["71.0", "74.2%"]}]),
        ("What target gross margin is projected for AI Inference API in Q4 2026?", "67.5%.", "table", [{"doc_name": Q4_DOC, "pages": [1], "keywords": ["67.5%"]}]),
        ("What is the Q4 2026 revenue target for Enterprise Support?", "$34.5M (+15.5% YoY) with 79.5% target gross margin.", "table", [{"doc_name": Q4_DOC, "pages": [1], "keywords": ["34.5", "79.5%"]}]),
        ("What is the Q4 2026 target for Professional Services?", "$18.0M revenue (+6.0% YoY) and 42.0% target gross margin.", "table", [{"doc_name": Q4_DOC, "pages": [1], "keywords": ["18.0", "42.0%"]}]),
        ("What consolidated target gross margin is implied in the Q4 2026 guidance table?", "70.8%.", "table", [{"doc_name": Q4_DOC, "pages": [1], "keywords": ["70.8%"]}]),

        # --- Q4 Page 2: Scanned Operations Memo (OCR) ---
        ("What is the document reference code and date of the scanned internal memo?", "Document Reference OPS-2026-Q4-019, dated October 14, 2026.", "ocr", [{"doc_name": Q4_DOC, "pages": [2], "keywords": ["OPS-2026-Q4-019"]}]),
        ("Who authored the scanned internal operations directive?", "VP Infrastructure & Security.", "ocr", [{"doc_name": Q4_DOC, "pages": [2], "keywords": ["Infrastructure"]}]),
        ("What is the approved Q4 2026 GPU cluster expansion budget?", "$48.0 million.", "ocr", [{"doc_name": Q4_DOC, "pages": [2], "keywords": ["48.0"]}]),
        ("How many H200 accelerators are targeted and in which regions?", "1,200 additional H200 accelerators across US-East and Frankfurt.", "ocr", [{"doc_name": Q4_DOC, "pages": [2], "keywords": ["1,200", "H200"]}]),
        ("What unit inference cost reduction is expected from Phase 2 GPU racks?", "22% per million tokens starting November 18, 2026.", "ocr", [{"doc_name": Q4_DOC, "pages": [2], "keywords": ["22%", "November 18"]}]),
        ("How is the dedicated tenant uptime SLA changing on December 1, 2026?", "It increases from 99.95% to 99.99%.", "ocr", [{"doc_name": Q4_DOC, "pages": [2], "keywords": ["99.99%"]}]),
        ("What volume discount applies to batch embedding endpoints?", "A 15% volume discount above 500M tokens per month.", "ocr", [{"doc_name": Q4_DOC, "pages": [2], "keywords": ["15%", "500M"]}]),
        ("When does the SOC 2 Type II surveillance audit conclude and what are the findings?", "November 25, 2026, with zero critical findings.", "ocr", [{"doc_name": Q4_DOC, "pages": [2], "keywords": ["SOC 2", "November 25"]}]),
        ("When does ISO 27001 recertification complete for EMEA sovereign cloud zones?", "December 12, 2026.", "ocr", [{"doc_name": Q4_DOC, "pages": [2], "keywords": ["ISO 27001", "December 12"]}]),
        ("What is the lead time for liquid-cooling manifolds and who is the secondary supplier?", "7 to 9 weeks; secondary supplier is Nordic Thermal Systems.", "ocr", [{"doc_name": Q4_DOC, "pages": [2], "keywords": ["Nordic Thermal"]}]),

        # --- Q4 Page 3: Regional Margin Chart & Headcount/FCF ---
        ("What are the Q4 gross margin targets by region in the margin trajectory chart?", "North America 74.0%, EMEA 69.2%, and APAC 65.5%.", "chart", [{"doc_name": Q4_DOC, "pages": [3], "keywords": ["74.0", "69.2", "65.5"]}]),
        ("How many basis points of margin expansion are targeted in EMEA from Q3 to Q4?", "From 66.0% in Q3 to 69.2% in Q4 (3.2 percentage points).", "chart", [{"doc_name": Q4_DOC, "pages": [3], "keywords": ["66.0", "69.2"]}]),
        ("What headcount is planned by the end of Q4 2026?", "1,210 employees (+70 net additions in AI security engineering and solutions architecture).", "text", [{"doc_name": Q4_DOC, "pages": [3], "keywords": ["1,210"]}]),
        ("What free cash flow margin and amount are planned for Q4 2026?", "20.2% FCF margin (~$45.9 million).", "text", [{"doc_name": Q4_DOC, "pages": [3], "keywords": ["20.2%", "45.9"]}]),

        # --- Cross-Document Comparison & Synthesis ---
        ("How does consolidated revenue compare between Q3 2026 actuals and Q4 2026 guidance midpoint?", "Q3 2026 was $205.0M (+34.0% YoY), while Q4 2026 guidance midpoint is $227.0M (+36.5% YoY).", "cross_doc", [{"doc_name": Q3_DOC, "pages": [1, 2], "keywords": ["205.0"]}, {"doc_name": Q4_DOC, "pages": [1], "keywords": ["227.0"]}]),
        ("How does AI Inference API revenue scale from Q3 2026 to Q4 2026 target?", "From $58.0M in Q3 2026 (+68.4% YoY) to $71.0M targeted in Q4 2026 (+74.2% YoY).", "cross_doc", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["58.0"]}, {"doc_name": Q4_DOC, "pages": [1], "keywords": ["71.0"]}]),
        ("Compare Q3 2026 and Q4 2026 Non-GAAP operating margins.", "Q3 actual was 21.4% and Q4 forecast is 22.8%.", "cross_doc", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["21.4%"]}, {"doc_name": Q4_DOC, "pages": [1], "keywords": ["22.8%"]}]),
        ("Compare capital expenditures in Q3 2026 versus planned GPU cluster CapEx in Q4 2026.", "Q3 CapEx was $31.2M (NVMe and edge nodes), increasing to $48.0M in Q4 for 1,200 H200 accelerators.", "cross_doc", [{"doc_name": Q3_DOC, "pages": [3], "keywords": ["31.2"]}, {"doc_name": Q4_DOC, "pages": [2, 3], "keywords": ["48.0"]}]),
        ("How does ending ARR grow from Q3 2026 actuals to the Q4 2026 forecast?", "From $780.0M in Q3 2026 to over $860.0M in Q4 2026.", "cross_doc", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["780.0"]}, {"doc_name": Q4_DOC, "pages": [1], "keywords": ["860.0"]}]),
        ("Compare employee headcount from Q3 2026 to the Q4 2026 plan.", "From 1,140 employees at end of Q3 to 1,210 planned by end of Q4 (+70 net additions).", "cross_doc", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["1,140"]}, {"doc_name": Q4_DOC, "pages": [3], "keywords": ["1,210"]}]),
        ("How does consolidated gross margin change between Q3 actual and Q4 target?", "From 69.1% in Q3 2026 to 70.8% target in Q4 2026.", "cross_doc", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["69.1%"]}, {"doc_name": Q4_DOC, "pages": [1], "keywords": ["70.8%"]}]),
        ("Compare Cloud Platform revenue and margin between Q3 2026 and Q4 2026 target.", "Q3 was $96.0M at 73.5% margin; Q4 target is $103.5M at 74.5% margin.", "cross_doc", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["96.0"]}, {"doc_name": Q4_DOC, "pages": [1], "keywords": ["103.5"]}]),
        ("How does platform uptime availability in Q3 compare with the new December 2026 dedicated tenant SLA?", "Q3 maintained 99.96% availability; starting December 1, 2026 dedicated tenant SLA increases from 99.95% to 99.99%.", "cross_doc", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["99.96%"]}, {"doc_name": Q4_DOC, "pages": [2], "keywords": ["99.99%"]}]),
        ("Compare Free Cash Flow margin and dollar level in Q3 2026 vs planned Q4 2026.", "Q3 FCF was $38.6M (18.8% margin); Q4 planned FCF is ~$45.9M (20.2% margin).", "cross_doc", [{"doc_name": Q3_DOC, "pages": [1], "keywords": ["38.6"]}, {"doc_name": Q4_DOC, "pages": [3], "keywords": ["45.9"]}]),
        ("How do APAC gross margins progress from Q3 actual to Q4 target?", "From 62.4% in Q3 to 65.5% targeted in Q4.", "cross_doc", [{"doc_name": Q3_DOC, "pages": [3], "keywords": ["62.4%"]}, {"doc_name": Q4_DOC, "pages": [3], "keywords": ["65.5%"]}]),
        ("Compare Professional Services revenue between Q3 2026 actuals and Q4 2026 target.", "Both Q3 actual and Q4 target are $18.0M, with gross margin rising slightly from 41.5% to 42.0%.", "cross_doc", [{"doc_name": Q3_DOC, "pages": [2], "keywords": ["18.0"]}, {"doc_name": Q4_DOC, "pages": [1], "keywords": ["18.0"]}]),
        # --- DOCX, TXT, MD Real Documents ---
        ("What encryption standard and prompt training rule does the AI Procurement Policy require?", "All third-party LLM and vector database vendors must support AES-256 data-at-rest encryption and zero training on customer prompts.", "text", [{"doc_name": POLICY_DOC, "pages": [1], "keywords": ["AES-256"]}]),
        ("What audit is required for Tier 1 (Internal) AI vendors in the Procurement Policy?", "SOC 2 Type II + ISO 27001.", "table", [{"doc_name": POLICY_DOC, "pages": [1], "keywords": ["SOC 2", "ISO 27001"]}]),
        ("In the Incident Runbook, what should be checked when retrieval latency exceeds 2500ms?", "Check Qdrant collection segment count and HNSW ef_construct / ef parameters, and verify FlashRank batch size is capped at 15.", "text", [{"doc_name": RUNBOOK_DOC, "pages": [1], "keywords": ["2500ms", "HNSW"]}]),
        ("What is the Gemini free-tier rate limit retry delay in the Incident Runbook?", "Exponential backoff retry starts at 4 seconds (up to 3 attempts).", "text", [{"doc_name": RUNBOOK_DOC, "pages": [1], "keywords": ["4 seconds"]}]),
        ("According to ADR-004, which dense embedding model and dimension does DocuMind AI use?", "Local all-MiniLM-L6-v2 dense vectors (384-d) paired with Qdrant sparse BM25-IDF vectors.", "text", [{"doc_name": ADR_DOC, "pages": [1], "keywords": ["all-MiniLM-L6-v2", "384"]}]),
        ("What is the target enterprise customer onboarding SLA in the Onboarding Checklist?", "5 business days from contract signature.", "text", [{"doc_name": ONBOARD_DOC, "pages": [1], "keywords": ["5 business days"]}]),
    ]

    return [
        EvalSample(
            sample_id=f"eval_{idx:03d}",
            question=q,
            ground_truth=gt,
            category=cat,
            expected_sources=sources,
        )
        for idx, (q, gt, cat, sources) in enumerate(raw_items[:60], start=1)
    ]


def save_dataset_jsonl(samples: list[EvalSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(asdict(sample), ensure_ascii=False) + "\n")
