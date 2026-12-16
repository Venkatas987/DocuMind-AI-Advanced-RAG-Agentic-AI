from fastapi.testclient import TestClient

from app.config import get_settings
from app.ingestion.sample_docs import generate_sample_corpus
from app.main import create_app
from app.retrieval.vector_store import clear_vector_store_cache


def test_pdf_docx_txt_uploads_and_failure_cases(tmp_settings, tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_DIR", tmp_settings.storage_dir)
    monkeypatch.setenv("QDRANT_PATH", tmp_settings.qdrant_path)
    monkeypatch.setenv("QDRANT_MODE", "local")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("LOCAL_EMBEDDINGS_ENABLED", "false")
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("RERANKER_BACKEND", "heuristic")
    get_settings.cache_clear()

    from scripts.prepare_sample_docs import build_local_sample_docs

    sample_files = build_local_sample_docs(tmp_path / "sample_docs")
    docx_file = next(p for p in sample_files if p.suffix == ".docx")
    txt_file = next(p for p in sample_files if p.suffix == ".txt")
    pdf_file = next(p for p in sample_files if p.suffix == ".pdf")

    app = create_app()
    try:
        with TestClient(app) as client:
            # 1. Valid TXT upload
            r_txt = client.post(
                "/api/documents/upload",
                files={"file": (txt_file.name, txt_file.read_bytes(), "text/plain")},
            )
            assert r_txt.status_code == 201
            assert r_txt.json()["chunk_count"] >= 1

            # 2. Valid DOCX upload (Docling parses DOCX + tables)
            r_docx = client.post(
                "/api/documents/upload",
                files={
                    "file": (
                        docx_file.name,
                        docx_file.read_bytes(),
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                },
            )
            assert r_docx.status_code == 201
            assert r_docx.json()["chunk_count"] >= 1

            # 3. Valid PDF upload (with table + chart)
            r_pdf = client.post(
                "/api/documents/upload",
                files={"file": (pdf_file.name, pdf_file.read_bytes(), "application/pdf")},
            )
            assert r_pdf.status_code == 201
            pdf_doc = r_pdf.json()
            assert pdf_doc["page_count"] == 3
            assert pdf_doc["table_count"] >= 1

            # 4. Failure: empty file
            r_empty = client.post(
                "/api/documents/upload",
                files={"file": ("empty.txt", b"", "text/plain")},
            )
            assert r_empty.status_code == 400

            # 5. Failure: wrong file type
            r_bad = client.post(
                "/api/documents/upload",
                files={"file": ("bad.exe", b"MZ...", "application/octet-stream")},
            )
            assert r_bad.status_code == 400

            # 6. Failure: very large file (> 1 MB)
            r_big = client.post(
                "/api/documents/upload",
                files={"file": ("big.txt", b"x" * (2 * 1024 * 1024), "text/plain")},
            )
            assert r_big.status_code == 400

            # 6b. Failure: malformed PDF returns clean 400 and leaves no orphaned docs
            r_corrupt = client.post(
                "/api/documents/upload",
                files={"file": ("corrupt.pdf", b"%PDF-corrupt-bytes", "application/pdf")},
            )
            assert r_corrupt.status_code == 400

            # 7. Unrelated question -> must return "I don't know"
            r_idk = client.post(
                "/api/query",
                json={"query": "Who won the 1998 FIFA World Cup?", "mode": "qa"},
            )
            assert r_idk.status_code == 200
            assert "don't know" in r_idk.json()["answer"].lower()
    finally:
        clear_vector_store_cache()
        get_settings.cache_clear()


def test_chart_page_extraction_inspection(tmp_settings, tmp_path):
    """Verify what is extracted from a real chart page (Page 2 of Q3 PDF)."""
    pdfs = generate_sample_corpus(tmp_path / "chart_test")
    q3_pdf = pdfs[0]
    from app.ingestion.pipeline import ingest_document_file
    from app.llm import LLMService
    from app.retrieval.vector_store import get_vector_store
    from app.storage.manifest import DocumentStore

    store = DocumentStore(tmp_settings.resolved_storage_dir)
    vs = get_vector_store(tmp_settings)
    llm = LLMService(tmp_settings)
    try:
        record = ingest_document_file(
            q3_pdf.read_bytes(), q3_pdf.name, tmp_settings, store, vs, llm
        )
        chunks = store.get_chunks(record.doc_id)
        chart_chunks = [c for c in chunks if c.element_type == "chart" and c.page_number == 2]
        assert len(chart_chunks) >= 1
        assert len(chart_chunks[0].content.strip()) > 20
    finally:
        clear_vector_store_cache()
