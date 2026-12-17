"""Download and catalog 35 real public documents for DocuMind AI evaluation.

Every document's exact public source URL is recorded in corpus_manifest.json.
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

CORPUS_DIR = Path(__file__).resolve().parents[2] / "data" / "eval_corpus"
SAMPLE_DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "sample_docs"

# Curated list of real public documents across formats and domains
REMOTE_SOURCES: list[dict[str, str]] = [
    # --- Research Papers (PDFs with tables, charts, dense text) ---
    {
        "filename": "03_Attention_Is_All_You_Need.pdf",
        "url": "https://arxiv.org/pdf/1706.03762.pdf",
        "category": "research_paper",
        "title": "Attention Is All You Need (Vaswani et al., 2017)",
    },
    {
        "filename": "04_Dense_Passage_Retrieval_Karpukhin.pdf",
        "url": "https://arxiv.org/pdf/2004.04906.pdf",
        "category": "research_paper",
        "title": "Dense Passage Retrieval for Open-Domain Question Answering (Karpukhin et al., 2020)",
    },
    {
        "filename": "05_BERT_Pretraining_Devlin.pdf",
        "url": "https://arxiv.org/pdf/1810.04805.pdf",
        "category": "research_paper",
        "title": "BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., 2018)",
    },
    {
        "filename": "06_LoRA_Low_Rank_Adaptation.pdf",
        "url": "https://arxiv.org/pdf/2106.09685.pdf",
        "category": "research_paper",
        "title": "LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)",
    },
    {
        "filename": "07_RAGAS_Evaluation_Framework.pdf",
        "url": "https://arxiv.org/pdf/2309.15217.pdf",
        "category": "research_paper",
        "title": "RAGAS: Automated Evaluation of Retrieval Augmented Generation (Es et al., 2023)",
    },
    {
        "filename": "08_HyDE_Hypothetical_Document_Embeddings.pdf",
        "url": "https://arxiv.org/pdf/2212.10496.pdf",
        "category": "research_paper",
        "title": "Precise Zero-Shot Dense Retrieval without Relevance Labels (Gao et al., 2022)",
    },
    {
        "filename": "09_ReAct_Reasoning_and_Acting.pdf",
        "url": "https://arxiv.org/pdf/2210.03629.pdf",
        "category": "research_paper",
        "title": "ReAct: Synergizing Reasoning and Acting in Language Models (Yao et al., 2022)",
    },
    {
        "filename": "10_ColBERT_Efficient_Passage_Search.pdf",
        "url": "https://arxiv.org/pdf/2004.12832.pdf",
        "category": "research_paper",
        "title": "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction (Khattab & Zaharia, 2020)",
    },
    {
        "filename": "11_Self_RAG_Asai.pdf",
        "url": "https://arxiv.org/pdf/2310.11511.pdf",
        "category": "research_paper",
        "title": "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection (Asai et al., 2023)",
    },
    {
        "filename": "12_CRAG_Corrective_RAG.pdf",
        "url": "https://arxiv.org/pdf/2401.15884.pdf",
        "category": "research_paper",
        "title": "Corrective Retrieval Augmented Generation (Yan et al., 2024)",
    },
    {
        "filename": "13_Docling_Technical_Report.pdf",
        "url": "https://arxiv.org/pdf/2408.09869.pdf",
        "category": "research_paper",
        "title": "Docling Technical Report (Auer et al., IBM Research, 2024)",
    },
    {
        "filename": "14_Sentence_BERT_Reimers.pdf",
        "url": "https://arxiv.org/pdf/1908.10084.pdf",
        "category": "research_paper",
        "title": "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks (Reimers & Gurevych, 2019)",
    },
    # --- Standards / Government / Security PDFs ---
    {
        "filename": "15_NIST_GenAI_Profile_600_1.pdf",
        "url": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf",
        "category": "standards_policy",
        "title": "NIST AI 600-1: Artificial Intelligence Risk Management Framework: Generative AI Profile",
    },
    {
        "filename": "16_NIST_SSDF_SP800_218.pdf",
        "url": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-218.pdf",
        "category": "standards_policy",
        "title": "NIST SP 800-218: Secure Software Development Framework (SSDF)",
    },
    {
        "filename": "17_OWASP_LLM_Top10_v1_1.pdf",
        "url": "https://owasp.org/www-project-top-10-for-large-language-model-applications/assets/PDF/OWASP-Top-10-for-LLMs-2023-v1_1.pdf",
        "category": "security_guide",
        "title": "OWASP Top 10 for Large Language Model Applications v1.1",
    },
    # --- Real Public Technical Specs (TXT - IETF RFCs) ---
    {
        "filename": "18_RFC_8259_JSON.txt",
        "url": "https://www.rfc-editor.org/rfc/rfc8259.txt",
        "category": "technical_spec",
        "title": "RFC 8259: The JavaScript Object Notation (JSON) Data Interchange Format",
    },
    {
        "filename": "19_RFC_6749_OAuth2.txt",
        "url": "https://www.rfc-editor.org/rfc/rfc6749.txt",
        "category": "technical_spec",
        "title": "RFC 6749: The OAuth 2.0 Authorization Framework",
    },
    {
        "filename": "20_RFC_7519_JWT.txt",
        "url": "https://www.rfc-editor.org/rfc/rfc7519.txt",
        "category": "technical_spec",
        "title": "RFC 7519: JSON Web Token (JWT)",
    },
    {
        "filename": "21_RFC_9110_HTTP_Semantics.txt",
        "url": "https://www.rfc-editor.org/rfc/rfc9110.txt",
        "category": "technical_spec",
        "title": "RFC 9110: HTTP Semantics",
    },
    {
        "filename": "22_RFC_7946_GeoJSON.txt",
        "url": "https://www.rfc-editor.org/rfc/rfc7946.txt",
        "category": "technical_spec",
        "title": "RFC 7946: The GeoJSON Format",
    },
    {
        "filename": "23_RFC_3986_URI_Syntax.txt",
        "url": "https://www.rfc-editor.org/rfc/rfc3986.txt",
        "category": "technical_spec",
        "title": "RFC 3986: Uniform Resource Identifier (URI): Generic Syntax",
    },
    # --- Real Public Markdown Docs ---
    {
        "filename": "24_FastAPI_README.md",
        "url": "https://raw.githubusercontent.com/fastapi/fastapi/master/README.md",
        "category": "documentation",
        "title": "FastAPI Official README",
    },
    {
        "filename": "25_Qdrant_README.md",
        "url": "https://raw.githubusercontent.com/qdrant/qdrant/master/README.md",
        "category": "documentation",
        "title": "Qdrant Vector Database Official README",
    },
    {
        "filename": "26_LangGraph_README.md",
        "url": "https://raw.githubusercontent.com/langchain-ai/langgraph/main/README.md",
        "category": "documentation",
        "title": "LangGraph Official README",
    },
    {
        "filename": "27_Docling_README.md",
        "url": "https://raw.githubusercontent.com/docling-project/docling/main/README.md",
        "category": "documentation",
        "title": "Docling Official README",
    },
    {
        "filename": "28_Sentence_Transformers_README.md",
        "url": "https://raw.githubusercontent.com/UKPLab/sentence-transformers/master/README.md",
        "category": "documentation",
        "title": "Sentence-Transformers Official README",
    },
    {
        "filename": "29_Pydantic_README.md",
        "url": "https://raw.githubusercontent.com/pydantic/pydantic/main/README.md",
        "category": "documentation",
        "title": "Pydantic Official README",
    },
    {
        "filename": "30_Ruff_README.md",
        "url": "https://raw.githubusercontent.com/astral-sh/ruff/main/README.md",
        "category": "documentation",
        "title": "Ruff Python Linter Official README",
    },
]


def _download_file(url: str, dest: Path) -> bool:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "DocuMindAI-EvalCorpus/1.0 (educational research)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = resp.read()
        if len(data) < 200:
            return False
        dest.write_bytes(data)
        return True
    except Exception as exc:
        print(f"[WARN] Failed {url}: {exc}")
        return False


def _create_scanned_pdf_from_pages(
    src_pdf: Path, out_pdf: Path, page_indices: list[int], dpi_scale: float = 1.8
) -> None:
    """Render selected pages of a real public PDF to raster images and save as a scanned PDF."""
    pdf = pdfium.PdfDocument(str(src_pdf))
    images: list[Image.Image] = []
    try:
        for idx in page_indices:
            if idx < len(pdf):
                page = pdf[idx]
                try:
                    img = page.render(scale=dpi_scale).to_pil().convert("RGB")
                    images.append(img)
                finally:
                    page.close()
    finally:
        pdf.close()

    if images:
        images[0].save(out_pdf, save_all=True, append_images=images[1:], format="PDF")


def _create_docx_from_text(src_txt: Path, out_docx: Path, title: str, max_chars: int = 18000) -> None:
    """Wrap real public text/markdown content into a DOCX file for DOCX ingestion evaluation."""
    import re

    from docx import Document

    text = src_txt.read_text(encoding="utf-8", errors="ignore")[:max_chars]
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    doc = Document()
    doc.add_heading(title, level=1)
    for para in text.split("\n\n"):
        cleaned = para.strip()
        if cleaned:
            doc.add_paragraph(cleaned)
    doc.save(str(out_docx))


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []

    # 1. Include the 2 existing real public PDFs from data/sample_docs
    existing_public = [
        {
            "filename": "01_RAG_Lewis_et_al_Paper.pdf",
            "source_url": "https://arxiv.org/pdf/2005.11401.pdf",
            "category": "research_paper",
            "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)",
        },
        {
            "filename": "02_NIST_AI_RMF_Report.pdf",
            "source_url": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf",
            "category": "standards_policy",
            "title": "NIST AI 100-1: Artificial Intelligence Risk Management Framework",
        },
    ]
    for item in existing_public:
        src = SAMPLE_DOCS_DIR / item["filename"]
        dst = CORPUS_DIR / item["filename"]
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
        if dst.exists():
            manifest.append(
                {
                    "doc_id": dst.stem,
                    "filename": item["filename"],
                    "file_type": "pdf",
                    "category": item["category"],
                    "title": item["title"],
                    "source_url": item["source_url"],
                    "size_bytes": dst.stat().st_size,
                }
            )

    # 2. Download remote public sources
    for item in REMOTE_SOURCES:
        dst = CORPUS_DIR / item["filename"]
        if not dst.exists():
            print(f"Downloading {item['filename']} ...")
            ok = _download_file(item["url"], dst)
            if not ok:
                continue
        manifest.append(
            {
                "doc_id": dst.stem,
                "filename": item["filename"],
                "file_type": dst.suffix.lstrip(".").lower(),
                "category": item["category"],
                "title": item["title"],
                "source_url": item["url"],
                "size_bytes": dst.stat().st_size,
            }
        )

    # 3. Create 2 real scanned-PDF variants (image-only PDFs of real public pages) for OCR testing
    scan_specs = [
        (
            "01_RAG_Lewis_et_al_Paper.pdf",
            "31_Scanned_RAG_Lewis_Pages1_3.pdf",
            [0, 1, 2],
            "https://arxiv.org/pdf/2005.11401.pdf (pages 1-3 rasterized as scanned PDF)",
            "Scanned Pages 1-3: Lewis et al. RAG Paper",
        ),
        (
            "15_NIST_GenAI_Profile_600_1.pdf",
            "32_Scanned_NIST_600_1_Pages1_3.pdf",
            [0, 1, 2],
            "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf (pages 1-3 rasterized as scanned PDF)",
            "Scanned Pages 1-3: NIST AI 600-1 GenAI Profile",
        ),
    ]
    for src_name, out_name, pages, src_url, title in scan_specs:
        src = CORPUS_DIR / src_name
        dst = CORPUS_DIR / out_name
        if src.exists() and not dst.exists():
            _create_scanned_pdf_from_pages(src, dst, pages)
        if dst.exists():
            manifest.append(
                {
                    "doc_id": dst.stem,
                    "filename": out_name,
                    "file_type": "scanned_pdf",
                    "category": "scanned_ocr",
                    "title": title,
                    "source_url": src_url,
                    "size_bytes": dst.stat().st_size,
                }
            )

    # 4. Create 2 real DOCX files from real public RFC/Markdown sources
    docx_specs = [
        (
            "18_RFC_8259_JSON.txt",
            "33_RFC_8259_JSON.docx",
            "https://www.rfc-editor.org/rfc/rfc8259.txt (converted to DOCX)",
            "RFC 8259: JSON Specification (DOCX)",
        ),
        (
            "26_LangGraph_README.md",
            "34_LangGraph_README.docx",
            "https://raw.githubusercontent.com/langchain-ai/langgraph/main/README.md (converted to DOCX)",
            "LangGraph Official Documentation (DOCX)",
        ),
    ]
    for src_name, out_name, src_url, title in docx_specs:
        src = CORPUS_DIR / src_name
        dst = CORPUS_DIR / out_name
        if src.exists() and not dst.exists():
            _create_docx_from_text(src, dst, title)
        if dst.exists():
            manifest.append(
                {
                    "doc_id": dst.stem,
                    "filename": out_name,
                    "file_type": "docx",
                    "category": "documentation",
                    "title": title,
                    "source_url": src_url,
                    "size_bytes": dst.stat().st_size,
                }
            )

    manifest_path = CORPUS_DIR / "corpus_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done! Total documents in corpus: {len(manifest)}")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
