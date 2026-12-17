import json
import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.memory import MemorySaver

from app.agents.graph import build_documind_graph
from app.api.rate_limit import SlidingWindowRateLimiter
from app.config import Settings, get_settings
from app.llm import DailyQuotaExceededError, LLMService
from app.models.schemas import QueryRequest, QueryResponse
from app.observability import record_query_metrics
from app.retrieval.vector_store import get_vector_store
from app.storage.manifest import DocumentStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["agent"])
_query_limiter = SlidingWindowRateLimiter(max_requests=40, window_seconds=60)
_CHECKPOINTER = MemorySaver()
_ANSWER_CACHE: dict[str, QueryResponse] = {}


def _cache_key(payload: QueryRequest, store: DocumentStore) -> str:
    docs_sig = ",".join(sorted(d.doc_id for d in store.list_documents()))
    schema_sig = json.dumps(payload.extraction_schema, sort_keys=True) if payload.extraction_schema else ""
    target_sig = ",".join(sorted(payload.doc_ids or []))
    return f"{docs_sig}|{payload.mode}|{target_sig}|{payload.top_k}|{schema_sig}|{payload.query.strip()}"


def _execute_query(payload: QueryRequest, settings: Settings, store: DocumentStore) -> QueryResponse:
    key = _cache_key(payload, store)
    if key in _ANSWER_CACHE:
        t0 = time.perf_counter()
        cached = _ANSWER_CACHE[key].model_copy(deep=True)
        cached.retrieval_stats["cache_hit"] = True
        dt_ms = round((time.perf_counter() - t0) * 1000, 2)
        record_query_metrics(dt_ms, failed=False)
        logger.info("query_completed %s", json.dumps({"cache_hit": True, "route": cached.mode_executed, "total_ms": dt_ms}))
        return cached

    t0 = time.perf_counter()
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
    except DailyQuotaExceededError as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000, 2)
        record_query_metrics(dt_ms, failed=True)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000, 2)
        record_query_metrics(dt_ms, failed=True)
        logger.exception("Agent execution failed for thread %s", thread_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Query processing failed. Please try again.",
        ) from exc

    dt_ms = round((time.perf_counter() - t0) * 1000, 2)
    record_query_metrics(dt_ms, failed=False)
    trace = final_state.get("trace", [])
    step_ms = {s.node: s.duration_ms for s in trace}
    logger.info(
        "query_completed %s",
        json.dumps(
            {
                "thread_id": thread_id,
                "cache_hit": False,
                "route": final_state.get("route", "qa"),
                "total_ms": dt_ms,
                "step_ms": step_ms,
                "citations": len(final_state.get("citations", [])),
            }
        ),
    )

    resp = QueryResponse(
        answer=final_state.get("answer", ""),
        mode_requested=payload.mode,
        mode_executed=final_state.get("route", "qa"),
        citations=final_state.get("citations", []),
        structured_data=final_state.get("structured_data"),
        comparison_matrix=final_state.get("comparison_matrix"),
        agent_trace=trace,
        retrieval_stats=final_state.get("retrieval_stats", {}),
        warnings=final_state.get("warnings", []),
    )
    if len(_ANSWER_CACHE) >= 128:
        _ANSWER_CACHE.clear()
    _ANSWER_CACHE[key] = resp.model_copy(deep=True)
    return resp


@router.post("/query", response_model=QueryResponse)
def query_documents(
    request: Request,
    payload: QueryRequest,
    settings: Settings = Depends(get_settings),
) -> QueryResponse:
    _query_limiter.check(request)
    store = DocumentStore(settings.resolved_storage_dir)
    return _execute_query(payload, settings, store)


@router.post("/query/stream")
def query_documents_stream(
    request: Request,
    payload: QueryRequest,
    settings: Settings = Depends(get_settings),
) -> StreamingResponse:
    """Stream agent trace steps, answer tokens, and final structured response via SSE."""
    _query_limiter.check(request)
    store = DocumentStore(settings.resolved_storage_dir)

    def _event_stream():
        resp = _execute_query(payload, settings, store)
        for step in resp.agent_trace:
            yield f"event: trace\ndata: {step.model_dump_json()}\n\n"
        words = resp.answer.split(" ")
        for idx in range(0, len(words), 6):
            piece = " ".join(words[idx : idx + 6]) + (" " if idx + 6 < len(words) else "")
            yield f"event: token\ndata: {json.dumps({'text': piece})}\n\n"
        yield f"event: done\ndata: {resp.model_dump_json()}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")
