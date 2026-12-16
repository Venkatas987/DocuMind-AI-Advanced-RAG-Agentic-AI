from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

ElementType = Literal["text", "table", "chart", "ocr"]
WorkflowMode = Literal["auto", "qa", "summarize", "extract", "compare"]
ExecutedMode = Literal["qa", "summarize", "extract", "compare"]


class BoundingBox(BaseModel):
    """Normalized page-relative coordinates in [0.0, 1.0] with top-left origin."""

    left: float = Field(ge=0.0, le=1.0)
    top: float = Field(ge=0.0, le=1.0)
    right: float = Field(ge=0.0, le=1.0)
    bottom: float = Field(ge=0.0, le=1.0)


class PageSummary(BaseModel):
    page_number: int = Field(ge=1)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    image_url: str
    has_ocr: bool = False
    element_counts: dict[str, int] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    element_type: ElementType
    section: str = ""
    content: str
    markdown_table: str | None = None
    chart_summary: str | None = None
    bbox: BoundingBox | None = None
    token_estimate: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    page_count: int = Field(ge=1)
    chunk_count: int = Field(ge=0)
    table_count: int = 0
    chart_count: int = 0
    chart_not_described_count: int = 0
    ocr_page_count: int = 0
    status: Literal["processing", "ready", "failed"] = "ready"
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime
    pages: list[PageSummary] = Field(default_factory=list)


class Citation(BaseModel):
    citation_index: int = Field(ge=1)
    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int = Field(ge=1)
    element_type: ElementType
    section: str = ""
    snippet: str
    score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    rerank_score: float | None = None
    bbox: BoundingBox | None = None
    page_image_url: str


class AgentTraceStep(BaseModel):
    node: str
    status: Literal["completed", "retried", "skipped"] = "completed"
    summary: str
    duration_ms: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    mode: WorkflowMode = "auto"
    doc_ids: list[str] | None = None
    top_k: int = Field(default=6, ge=1, le=20)
    extraction_schema: dict[str, Any] | None = None
    thread_id: str | None = None


class ComparisonRow(BaseModel):
    criterion: str
    values: dict[str, str]
    citation_indices: list[int] = Field(default_factory=list)


class QueryResponse(BaseModel):
    answer: str
    mode_requested: WorkflowMode
    mode_executed: ExecutedMode
    citations: list[Citation] = Field(default_factory=list)
    structured_data: dict[str, Any] | list[Any] | None = None
    comparison_matrix: list[ComparisonRow] | None = None
    agent_trace: list[AgentTraceStep] = Field(default_factory=list)
    retrieval_stats: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    qdrant_mode: str
    qdrant_connected: bool
    gemini_configured: bool
    ocr_enabled: bool
    reranker_backend: str
    document_count: int
    collection_points: int
    chart_vision_errors: int = 0
    query_total: int = 0
    error_rate: float = 0.0
    p50_query_ms: float = 0.0
    p95_query_ms: float = 0.0
