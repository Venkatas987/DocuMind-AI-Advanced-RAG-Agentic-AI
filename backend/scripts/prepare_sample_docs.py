"""Populate data/sample_docs/ with realistic multimodal documents across PDF, DOCX, TXT, and scanned/chart PDFs."""

from pathlib import Path

from docx import Document as DocxDocument

from app.ingestion.sample_docs import generate_sample_corpus


def build_local_sample_docs(sample_dir: Path) -> list[Path]:
    sample_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1-2. Multimodal PDFs with tables, matplotlib charts, and a full-page scanned OCR memo
    created.extend(generate_sample_corpus(sample_dir))

    # 3. Real DOCX document with headings, paragraphs, and a structured table
    docx_path = sample_dir / "03_Enterprise_AI_Procurement_Policy.docx"
    doc = DocxDocument()
    doc.add_heading("Enterprise AI Procurement & Security Policy", level=1)
    doc.add_paragraph(
        "Effective Date: October 1, 2026. Owner: Information Security & Architecture Board. "
        "All third-party LLM and vector database vendors must support data-at-rest encryption "
        "(AES-256) and zero training on customer prompts."
    )
    doc.add_heading("Approved Vendor Tiers", level=2)
    table = doc.add_table(rows=4, cols=3)
    headers = ["Tier", "Max Data Classification", "Required Audit"]
    for idx, text in enumerate(headers):
        table.rows[0].cells[idx].text = text
    rows = [
        ("Tier 1 (Internal)", "Confidential / PII", "SOC 2 Type II + ISO 27001"),
        ("Tier 2 (Standard)", "Internal Business", "SOC 2 Type II"),
        ("Tier 3 (Sandbox)", "Public / Synthetic", "Security Questionnaire"),
    ]
    for r_idx, row_vals in enumerate(rows, start=1):
        for c_idx, val in enumerate(row_vals):
            table.rows[r_idx].cells[c_idx].text = val
    doc.save(docx_path)
    created.append(docx_path)

    # 4. Real TXT document (incident runbook)
    txt_path = sample_dir / "04_RAG_Incident_Runbook.txt"
    txt_path.write_text(
        "DOCUMIND AI — PRODUCTION INCIDENT RUNBOOK\n"
        "Version: 2.4 | Updated: November 2026\n\n"
        "1. High Retrieval Latency (> 2500ms)\n"
        "- Check Qdrant collection segment count and HNSW ef_construct / ef parameters.\n"
        "- Verify FlashRank cross-encoder batch size is capped at 15 candidates.\n\n"
        "2. Gemini Free-Tier 429 Rate Limits\n"
        "- Exponential backoff retry starts at 4 seconds (up to 3 attempts).\n"
        "- If quota is exhausted, switch to extractive fallback mode temporarily.\n",
        encoding="utf-8",
    )
    created.append(txt_path)

    # 5. Real Markdown document (deployment checklist)
    md_path = sample_dir / "05_Architecture_Decision_Record.md"
    md_path.write_text(
        "# ADR-004: Hybrid Retrieval with Qdrant & Local Embeddings\n\n"
        "## Decision\n"
        "DocuMind AI pairs local `all-MiniLM-L6-v2` dense vectors (384-d) with Qdrant sparse "
        "BM25-IDF vectors fused via Reciprocal Rank Fusion (RRF), followed by reranking.\n\n"
        "## Consequences\n"
        "- Zero per-token embedding cost.\n"
        "- Exact keyword and metric recall (e.g., `OPS-2026-Q4-019`) alongside semantic search.\n",
        encoding="utf-8",
    )
    created.append(md_path)

    # 6. Additional DOCX (onboarding guide)
    docx2_path = sample_dir / "06_Customer_Onboarding_Checklist.docx"
    doc2 = DocxDocument()
    doc2.add_heading("Enterprise Customer Onboarding Checklist", level=1)
    doc2.add_paragraph(
        "Target onboarding SLA is 5 business days from contract signature. "
        "Week 1 includes connector setup, Qdrant index provisioning, and 20-query accuracy sign-off."
    )
    doc2.save(docx2_path)
    created.append(docx2_path)

    return created


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "data" / "sample_docs"
    files = build_local_sample_docs(out)
    for f in files:
        print(f"Created: {f.name} ({f.stat().st_size} bytes)")
