import pytest

from app.ingestion.pipeline import ingest_document_file
from app.ingestion.sample_docs import generate_sample_corpus
from app.llm import LLMService
from app.retrieval.vector_store import clear_vector_store_cache, get_vector_store
from app.storage.manifest import DocumentStore


def test_ingest_markdown_and_error_cases(tmp_settings):
    store = DocumentStore(tmp_settings.resolved_storage_dir)
    vs = get_vector_store(tmp_settings)
    llm = LLMService(tmp_settings)

    try:
        # Empty file rejected
        with pytest.raises(ValueError, match="empty"):
            ingest_document_file(b"", "empty.txt", tmp_settings, store, vs, llm)

        # Unsupported extension rejected
        with pytest.raises(ValueError, match="Unsupported"):
            ingest_document_file(b"hello", "malware.exe", tmp_settings, store, vs, llm)

        # Oversized file rejected
        tmp_settings.max_upload_mb = 1
        with pytest.raises(ValueError, match="maximum allowed size"):
            ingest_document_file(b"a" * (2 * 1024 * 1024), "big.txt", tmp_settings, store, vs, llm)

        # Valid Markdown ingestion
        md_bytes = b"# Architecture Overview\n\nDocuMind AI uses Docling, Qdrant, and LangGraph.\n\n## Retrieval\n\nHybrid search fuses dense vectors and BM25."
        record = ingest_document_file(md_bytes, "notes.md", tmp_settings, store, vs, llm)
        assert record.filename == "notes.md"
        assert record.page_count == 1
        assert record.chunk_count >= 1
        assert store.page_image_path(record.doc_id, 1).exists()
    finally:
        clear_vector_store_cache()


def test_ingest_multimodal_pdfs_with_docling_tables_charts_and_ocr(tmp_settings, tmp_path):
    store = DocumentStore(tmp_settings.resolved_storage_dir)
    vs = get_vector_store(tmp_settings)
    llm = LLMService(tmp_settings)

    try:
        pdfs = generate_sample_corpus(tmp_path / "samples")
        assert len(pdfs) == 2

        q3_record = ingest_document_file(
            pdfs[0].read_bytes(), pdfs[0].name, tmp_settings, store, vs, llm
        )
        assert q3_record.page_count == 3
        assert q3_record.table_count >= 1
        assert q3_record.chunk_count >= 3
        for pno in range(1, 4):
            assert store.page_image_path(q3_record.doc_id, pno).exists()

        q3_chunks = store.get_chunks(q3_record.doc_id)
        assert any(c.element_type == "table" and c.page_number == 2 for c in q3_chunks)

        q4_record = ingest_document_file(
            pdfs[1].read_bytes(), pdfs[1].name, tmp_settings, store, vs, llm
        )
        assert q4_record.page_count == 3
        assert q4_record.table_count >= 1
        q4_chunks = store.get_chunks(q4_record.doc_id)

        # Verify scanned page 2 OCR extracted key directive details
        page2_text = " ".join(c.content for c in q4_chunks if c.page_number == 2)
        assert "48.0" in page2_text or "H200" in page2_text or "SOC 2" in page2_text
    finally:
        clear_vector_store_cache()
