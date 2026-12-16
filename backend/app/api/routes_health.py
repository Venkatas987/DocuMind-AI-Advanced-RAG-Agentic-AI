import logging

from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.models.schemas import HealthResponse
from app.observability import get_runtime_metrics
from app.storage.manifest import DocumentStore

logger = logging.getLogger(__name__)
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
    except Exception as exc:
        logger.warning("Qdrant health check failed (%s): %s", type(exc).__name__, exc)
        qdrant_connected = False

    rt = get_runtime_metrics()
    return HealthResponse(
        status="ok" if qdrant_connected else "degraded",
        qdrant_mode=settings.qdrant_mode,
        qdrant_connected=qdrant_connected,
        gemini_configured=settings.gemini_configured,
        ocr_enabled=settings.ocr_enabled,
        reranker_backend=settings.reranker_backend,
        document_count=len(docs),
        collection_points=collection_points,
        chart_vision_errors=int(rt["chart_vision_errors"]),
        query_total=int(rt["query_total"]),
        error_rate=float(rt["error_rate"]),
        p50_query_ms=float(rt["p50_query_ms"]),
        p95_query_ms=float(rt["p95_query_ms"]),
    )
