"""Index the 34-document real public corpus into a dedicated local Qdrant store."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from datetime import UTC, datetime  # noqa: E402

from app.config import Settings  # noqa: E402
from app.ingestion.chunker import ExtractedElement, chunk_extracted_elements  # noqa: E402
from app.ingestion.docling_parser import _run_rapidocr_on_image  # noqa: E402
from app.ingestion.page_renderer import render_document_pages  # noqa: E402
from app.ingestion.pipeline import ingest_document_file  # noqa: E402
from app.llm import LLMService  # noqa: E402
from app.models.schemas import DocumentRecord  # noqa: E402
from app.retrieval.vector_store import get_vector_store  # noqa: E402
from app.storage.manifest import DocumentStore  # noqa: E402

CORPUS_DIR = BACKEND_DIR.parent / "data" / "eval_corpus"
EVAL_STORAGE = BACKEND_DIR / "data" / "eval_corpus_storage"
EVAL_QDRANT = BACKEND_DIR / "data" / "eval_corpus_qdrant"


def main() -> None:
    manifest = json.loads((CORPUS_DIR / "corpus_manifest.json").read_text(encoding="utf-8"))
    settings = Settings(
        qdrant_mode="local",
        qdrant_path=str(EVAL_QDRANT),
        qdrant_collection="documind_eval_v3",
        storage_dir=str(EVAL_STORAGE),
        max_upload_mb=150,  # Allow >50MB public OWASP PDF in offline eval corpus
        vision_chart_enrichment=False,  # Keep bulk indexing 100% local & free-quota safe
        ocr_enabled=True,
    )
    store = DocumentStore(EVAL_STORAGE)
    vector_store = get_vector_store(settings)
    llm_service = LLMService(settings)

    existing_ids = {d.doc_id for d in store.list_documents()}
    total_chunks = 0
    t_all = time.perf_counter()

    # Sort smallest files first so txt/md/docx/scanned finish immediately, then PDFs
    manifest_sorted = sorted(manifest, key=lambda e: int(e.get("size_bytes", 0)))

    for idx, entry in enumerate(manifest_sorted, start=1):
        doc_id = str(entry["doc_id"])
        filename = str(entry["filename"])
        file_path = CORPUS_DIR / filename
        if not file_path.exists():
            print(f"[{idx}/{len(manifest)}] MISSING {filename}")
            continue
        if doc_id in existing_ids:
            chunks = store.get_chunks(doc_id)
            total_chunks += len(chunks)
            print(f"[{idx}/{len(manifest)}] SKIP (already indexed) {filename} ({len(chunks)} chunks)")
            continue

        t0 = time.perf_counter()
        try:
            if int(entry.get("size_bytes", 0)) > 50_000_000 and filename.endswith(".pdf"):
                # Fast page-OCR path for huge >50MB graphic-exported PDFs
                src_path = store.source_path(doc_id, filename)
                src_path.write_bytes(file_path.read_bytes())
                pages = render_document_pages(src_path, doc_id, store, scale=1.0)
                elems: list[ExtractedElement] = []
                for p in pages:
                    txt = _run_rapidocr_on_image(store.page_image_path(doc_id, p.page_number))
                    if txt:
                        p.has_ocr = True
                        elems.append(ExtractedElement(page_number=p.page_number, element_type="ocr", content=txt))
                chunks = chunk_extracted_elements(elems, doc_id, filename, settings.chunk_size, settings.chunk_overlap)
                vecs = llm_service.embed_texts([c.content for c in chunks]) if chunks else []
                vector_store.upsert_chunks(chunks, dense_vectors=vecs or None)
                record = DocumentRecord(
                    doc_id=doc_id,
                    filename=filename,
                    file_type="pdf",
                    file_size_bytes=file_path.stat().st_size,
                    page_count=len(pages),
                    chunk_count=len(chunks),
                    ocr_page_count=sum(1 for p in pages if p.has_ocr),
                    status="ready",
                    created_at=datetime.now(UTC),
                    pages=pages,
                )
                store.save_document(record, chunks)
            else:
                per_doc_settings = settings.model_copy(
                    update={"ocr_enabled": entry.get("file_type") == "scanned_pdf"}
                )
                record = ingest_document_file(
                    source_bytes=file_path.read_bytes(),
                    filename=filename,
                    settings=per_doc_settings,
                    store=store,
                    vector_store=vector_store,
                    llm_service=llm_service,
                    doc_id=doc_id,
                )
            total_chunks += record.chunk_count
            dt = time.perf_counter() - t0
            print(
                f"[{idx}/{len(manifest)}] OK {filename}: "
                f"{record.page_count}p, {record.chunk_count} chunks ({dt:.1f}s)"
            )
        except Exception as exc:
            print(f"[{idx}/{len(manifest)}] FAIL {filename}: {exc}")

    pts = vector_store.client.count(collection_name=vector_store.collection_name).count
    print(
        f"\nFinished indexing {len(store.list_documents())} documents, "
        f"{total_chunks} chunks, {pts} Qdrant points "
        f"in {time.perf_counter() - t_all:.1f}s"
    )


if __name__ == "__main__":
    main()
