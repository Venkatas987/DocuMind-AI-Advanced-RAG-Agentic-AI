from typing import Any, TypedDict

from app.models.schemas import AgentTraceStep, Citation, ComparisonRow, ExecutedMode, WorkflowMode
from app.retrieval.reranker import RankedHit


class DocuMindState(TypedDict, total=False):
    """Stateful execution payload passed across LangGraph nodes."""

    query: str
    mode_requested: WorkflowMode
    route: ExecutedMode
    doc_ids: list[str] | None
    top_k: int
    extraction_schema: dict[str, Any] | None

    # Retrieval & self-correction state
    active_query: str
    sub_queries: list[str]
    retrieved_hits: list[RankedHit]
    retry_count: int
    should_retry: bool
    context_sufficient: bool
    grading_reason: str

    # Generation & citation grounding
    answer: str
    citations: list[Citation]
    structured_data: dict[str, Any] | list[Any] | None
    comparison_matrix: list[ComparisonRow] | None

    # Observability
    trace: list[AgentTraceStep]
    retrieval_stats: dict[str, Any]
    warnings: list[str]
    token_usage: dict[str, int]
