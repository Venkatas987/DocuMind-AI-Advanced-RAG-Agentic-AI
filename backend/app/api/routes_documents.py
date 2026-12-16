import logging
import re
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse

from app.api.rate_limit import SlidingWindowRateLimiter
from app.config import Settings, get_settings
from app.ingestion.pipeline import ingest_document_file
from app.ingestion.sample_docs import generate_sample_corpus
from app.llm import LLMService
from app.models.schemas import DocumentChunk, DocumentRecord
from app.retrieval.vector_store import get_vector_store
from app.storage.manifest import DocumentStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["documents"])
_upload_limiter = SlidingWindowRateLimiter(max_requests=20, window_seconds=60)
_VALID_DOC_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{3,64}$")


def _validate_doc_id(doc_id: str) -> str:
    if not _VALID_DOC_ID_RE.match(doc_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid document ID format.",
        )
    return doc_id


def get_store(settings: Settings = Depends(get_settings)) -> DocumentStore:
    return DocumentStore(settings.resolved_storage_dir)


@router.get("", response_model=list[DocumentRecord])
def list_documents(store: DocumentStore = Depends(get_store)) -> list[DocumentRecord]:
    return store.list_documents()


@router.post("/upload", response_model=DocumentRecord, status_code=status.HTTP_201_CREATED)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    store: DocumentStore = Depends(get_store),
) -> DocumentRecord:
    _upload_limiter.check(request)
    raw_bytes = await file.read()
    filename = file.filename or "uploaded_document.pdf"
    vector_store = get_vector_store(settings)
    llm_service = LLMService(settings)

    try:
        return ingest_document_file(
            source_bytes=raw_bytes,
            filename=filename,
            settings=settings,
            store=store,
            vector_store=vector_store,
            llm_service=llm_service,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Document ingestion failed for %s", filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document ingestion failed due to an internal processing error.",
        ) from exc


@router.post("/demo-seed", response_model=list[DocumentRecord], status_code=status.HTTP_201_CREATED)
def seed_demo_documents(
    request: Request,
    settings: Settings = Depends(get_settings),
    store: DocumentStore = Depends(get_store),
) -> list[DocumentRecord]:
    """Generate and ingest two sample multimodal PDFs (tables, charts, and scanned OCR)."""
    _upload_limiter.check(request)
    existing = {doc.filename: doc for doc in store.list_documents()}
    sample_dir = Path(settings.resolved_storage_dir) / "_demo_corpus"
    sample_paths = generate_sample_corpus(sample_dir)

    vector_store = get_vector_store(settings)
    llm_service = LLMService(settings)

    seeded: list[DocumentRecord] = []
    try:
        for pdf_path in sample_paths:
            if pdf_path.name in existing:
                seeded.append(existing[pdf_path.name])
                continue
            record = ingest_document_file(
                source_bytes=pdf_path.read_bytes(),
                filename=pdf_path.name,
                settings=settings,
                store=store,
                vector_store=vector_store,
                llm_service=llm_service,
            )
            seeded.append(record)
        return seeded
    except Exception as exc:
        logger.exception("Demo seed failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Demo seed failed due to an internal processing error.",
        ) from exc


@router.get("/{doc_id}", response_model=DocumentRecord)
def get_document(doc_id: str, store: DocumentStore = Depends(get_store)) -> DocumentRecord:
    _validate_doc_id(doc_id)
    record = store.get_document(doc_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return record


@router.get("/{doc_id}/chunks", response_model=list[DocumentChunk])
def get_document_chunks(
    doc_id: str, store: DocumentStore = Depends(get_store)
) -> list[DocumentChunk]:
    _validate_doc_id(doc_id)
    if store.get_document(doc_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return store.get_chunks(doc_id)


@router.get("/{doc_id}/pages/{page_number}/image")
def get_page_image(
    doc_id: str,
    page_number: int,
    store: DocumentStore = Depends(get_store),
) -> FileResponse:
    _validate_doc_id(doc_id)
    if page_number < 1:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid page number.")
    img_path = store.page_image_path(doc_id, page_number)
    if not img_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Rendered image for page {page_number} not found.",
        )
    return FileResponse(path=img_path, media_type="image/png")


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    doc_id: str,
    settings: Settings = Depends(get_settings),
    store: DocumentStore = Depends(get_store),
) -> None:
    _validate_doc_id(doc_id)
    if store.get_document(doc_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    vector_store = get_vector_store(settings)
    vector_store.delete_document(doc_id)
    store.delete_document(doc_id)
