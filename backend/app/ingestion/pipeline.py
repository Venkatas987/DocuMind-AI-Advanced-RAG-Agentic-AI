import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from app.config import Settings
from app.ingestion.chunker import chunk_extracted_elements
from app.ingestion.docling_parser import SUPPORTED_EXTENSIONS, parse_multimodal_document
from app.ingestion.page_renderer import render_document_pages
from app.llm import LLMService
from app.models.schemas import DocumentRecord
from app.retrieval.vector_store import QdrantHybridStore
from app.storage.manifest import DocumentStore


def ingest_document_file(
    source_bytes: bytes,
    filename: str,
    settings: Settings,
    store: DocumentStore,
    vector_store: QdrantHybridStore,
    llm_service: LLMService,
    doc_id: str | None = None,
) -> DocumentRecord:
    """Run full multimodal ingestion: save -> render pages -> Docling/OCR -> chunk -> Qdrant."""
    if not source_bytes:
        raise ValueError("Uploaded file is empty (0 bytes).")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(source_bytes) > max_bytes:
        raise ValueError(
            f"File exceeds maximum allowed size of {settings.max_upload_mb} MB."
        )

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    assigned_id = doc_id or f"doc_{uuid.uuid4().hex[:12]}"
    source_path = store.source_path(assigned_id, filename)
    source_path.write_bytes(source_bytes)

    try:
        pages = render_document_pages(source_path, assigned_id, store)
        page_count = max(len(pages), 1)

        elements = parse_multimodal_document(
            source_path=source_path,
            doc_id=assigned_id,
            page_count=page_count,
            settings=settings,
            store=store,
            llm_service=llm_service,
        )
    except ValueError:
        store.delete_document(assigned_id)
        raise
    except Exception as exc:
        store.delete_document(assigned_id)
        raise ValueError(
            "Could not parse document. The file may be corrupted, encrypted, or malformed."
        ) from exc

    if not elements:
        store.delete_document(assigned_id)
        raise ValueError("No readable text, tables, charts, or OCR content could be extracted.")

    chunks = chunk_extracted_elements(
        elements=elements,
        doc_id=assigned_id,
        doc_name=Path(filename).name,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    # Embed dense vectors locally with sentence-transformers; sparse BM25 vectors always index
    dense_vectors: list[list[float]] | None = None
    if llm_service.embeddings_ready and chunks:
        texts = [
            f"{c.section}\n{c.content}".strip() if c.section else c.content
            for c in chunks
        ]
        dense_vectors = _batch_embed(llm_service, texts, batch_size=64)

    vector_store.upsert_chunks(chunks, dense_vectors=dense_vectors)

    # Update per-page element counts and OCR indicators
    counts_by_page: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for chunk in chunks:
        counts_by_page[chunk.page_number][chunk.element_type] += 1

    ocr_pages: set[int] = set()
    for page in pages:
        p_counts = dict(counts_by_page.get(page.page_number, {}))
        page.element_counts = p_counts
        if p_counts.get("ocr", 0) > 0:
            page.has_ocr = True
            ocr_pages.add(page.page_number)

    not_described = sum(1 for c in chunks if c.metadata.get("chart_not_described"))
    doc_warnings: list[str] = []
    if not_described > 0:
        doc_warnings.append(f"{not_described} chart(s) could not be described by vision model.")

    record = DocumentRecord(
        doc_id=assigned_id,
        filename=Path(filename).name,
        file_type=ext.lstrip("."),
        file_size_bytes=len(source_bytes),
        page_count=page_count,
        chunk_count=len(chunks),
        table_count=sum(1 for c in chunks if c.element_type == "table"),
        chart_count=sum(1 for c in chunks if c.element_type == "chart"),
        chart_not_described_count=not_described,
        ocr_page_count=len(ocr_pages),
        status="ready",
        warnings=doc_warnings,
        created_at=datetime.now(UTC),
        pages=pages,
    )
    store.save_document(record, chunks)
    return record


def _batch_embed(
    llm_service: LLMService,
    texts: list[str],
    batch_size: int = 64,
) -> list[list[float]]:
    all_vecs: list[list[float]] = []
    for idx in range(0, len(texts), batch_size):
        batch = texts[idx : idx + batch_size]
        all_vecs.extend(llm_service.embed_texts(batch))
    return all_vecs
