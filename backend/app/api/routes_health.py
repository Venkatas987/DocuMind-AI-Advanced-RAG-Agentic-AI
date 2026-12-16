from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.models.schemas import HealthResponse
from app.storage.manifest import DocumentStore

router = APIRouter(prefix="/api", tags=["health"])


def get_store(settings: Settings = Depends(get_settings)) -> DocumentStore:
    return DocumentStore(settings.resolved_storage_dir)


@router.get("/health", response_model=HealthResponse)
def health_check(
    settings: Settings = Depends(get_settings),
    store: DocumentStore = Depends(get_store),
) -> HealthResponse:
    """Return service health and module readiness status."""
    docs = store.list_documents()
    qdrant_connected = False
    collection_points = 0

    try:
        from app.retrieval.vector_store import get_vector_store

        vs = get_vector_store(settings)
        qdrant_connected, collection_points = vs.health_status()
    except Exception:
        qdrant_connected = False

    return HealthResponse(
        status="ok" if qdrant_connected else "degraded",
        qdrant_mode=settings.qdrant_mode,
        qdrant_connected=qdrant_connected,
        gemini_configured=settings.gemini_configured,
        ocr_enabled=settings.ocr_enabled,
        reranker_backend=settings.reranker_backend,
        document_count=len(docs),
        collection_points=collection_points,
    )
