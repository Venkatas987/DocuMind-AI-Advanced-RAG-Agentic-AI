import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from langgraph.checkpoint.memory import MemorySaver

from app.agents.graph import build_documind_graph
from app.api.rate_limit import SlidingWindowRateLimiter
from app.config import Settings, get_settings
from app.llm import LLMService
from app.models.schemas import QueryRequest, QueryResponse
from app.retrieval.vector_store import get_vector_store
from app.storage.manifest import DocumentStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["agent"])
_query_limiter = SlidingWindowRateLimiter(max_requests=40, window_seconds=60)
_CHECKPOINTER = MemorySaver()


@router.post("/query", response_model=QueryResponse)
def query_documents(
    request: Request,
    payload: QueryRequest,
    settings: Settings = Depends(get_settings),
) -> QueryResponse:
    _query_limiter.check(request)
    store = DocumentStore(settings.resolved_storage_dir)
    vector_store = get_vector_store(settings)
    llm_service = LLMService(settings)

    graph = build_documind_graph(
        settings=settings,
        store=store,
        vector_store=vector_store,
        llm_service=llm_service,
        checkpointer=_CHECKPOINTER,
    )

    thread_id = payload.thread_id or f"thread_{uuid.uuid4().hex[:10]}"
    initial_state = {
        "query": payload.query,
        "mode_requested": payload.mode,
        "doc_ids": payload.doc_ids,
        "top_k": payload.top_k,
        "extraction_schema": payload.extraction_schema,
        "trace": [],
        "warnings": [],
    }

    try:
        final_state = graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": thread_id}},
        )
    except Exception as exc:
        logger.exception("Agent execution failed for thread %s", thread_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Query processing failed. Please try again.",
        ) from exc

    return QueryResponse(
        answer=final_state.get("answer", ""),
        mode_requested=payload.mode,
        mode_executed=final_state.get("route", "qa"),
        citations=final_state.get("citations", []),
        structured_data=final_state.get("structured_data"),
        comparison_matrix=final_state.get("comparison_matrix"),
        agent_trace=final_state.get("trace", []),
        retrieval_stats=final_state.get("retrieval_stats", {}),
        warnings=final_state.get("warnings", []),
    )
