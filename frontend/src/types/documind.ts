export type ElementType = "text" | "table" | "chart" | "ocr";
export type WorkflowMode = "auto" | "qa" | "summarize" | "extract" | "compare";
export type ExecutedMode = "qa" | "summarize" | "extract" | "compare";

export interface BoundingBox {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface PageSummary {
  page_number: number;
  width: number;
  height: number;
  image_url: string;
  has_ocr: boolean;
  element_counts: Record<string, number>;
}

export interface DocumentRecord {
  doc_id: string;
  filename: string;
  file_type: string;
  file_size_bytes: number;
  page_count: number;
  chunk_count: number;
  table_count: number;
  chart_count: number;
  ocr_page_count: number;
  status: "processing" | "ready" | "failed";
  error?: string | null;
  created_at: string;
  pages: PageSummary[];
}

export interface Citation {
  citation_index: number;
  chunk_id: string;
  doc_id: string;
  doc_name: string;
  page_number: number;
  element_type: ElementType;
  section: string;
  snippet: string;
  score: number;
  dense_score?: number | null;
  sparse_score?: number | null;
  rerank_score?: number | null;
  bbox?: BoundingBox | null;
  page_image_url: string;
}

export interface AgentTraceStep {
  node: string;
  status: "completed" | "retried" | "skipped";
  summary: string;
  duration_ms: number;
  details: Record<string, unknown>;
}

export interface ComparisonRow {
  criterion: string;
  values: Record<string, string>;
  citation_indices: number[];
}

export interface QueryResponse {
  answer: string;
  mode_requested: WorkflowMode;
  mode_executed: ExecutedMode;
  citations: Citation[];
  structured_data?: Record<string, unknown> | unknown[] | null;
  comparison_matrix?: ComparisonRow[] | null;
  agent_trace: AgentTraceStep[];
  retrieval_stats: Record<string, unknown>;
  warnings: string[];
}

export interface HealthResponse {
  status: "ok" | "degraded";
  qdrant_mode: string;
  qdrant_connected: boolean;
  gemini_configured: boolean;
  ocr_enabled: boolean;
  reranker_backend: string;
  document_count: number;
  collection_points: number;
  chart_vision_errors?: number;
  query_total?: number;
  error_rate?: number;
  p50_query_ms?: number;
  p95_query_ms?: number;
}

export interface DocumentChunk {
  chunk_id: string;
  doc_id: string;
  doc_name: string;
  page_number: number;
  chunk_index: number;
  element_type: ElementType;
  section: string;
  content: string;
  markdown_table?: string | null;
  chart_summary?: string | null;
  bbox?: BoundingBox | null;
}
