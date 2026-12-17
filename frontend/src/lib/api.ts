import type {
  DocumentChunk,
  DocumentRecord,
  HealthResponse,
  QueryResponse,
  WorkflowMode,
} from "@/types/documind";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "";

async function parseError(resp: Response): Promise<string> {
  try {
    const data = await resp.json();
    if (typeof data?.detail === "string") return data.detail;
    return JSON.stringify(data);
  } catch {
    return `${resp.status} ${resp.statusText}`;
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch(`${API_BASE}/api/health`, { cache: "no-store" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function fetchDocuments(): Promise<DocumentRecord[]> {
  const resp = await fetch(`${API_BASE}/api/documents`, { cache: "no-store" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function uploadDocument(file: File): Promise<DocumentRecord> {
  const form = new FormData();
  form.append("file", file);
  const resp = await fetch(`${API_BASE}/api/documents/upload`, {
    method: "POST",
    body: form,
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function seedDemoDocuments(): Promise<DocumentRecord[]> {
  const resp = await fetch(`${API_BASE}/api/documents/demo-seed`, { method: "POST" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function deleteDocument(docId: string): Promise<void> {
  const resp = await fetch(`${API_BASE}/api/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
  });
  if (!resp.ok) throw new Error(await parseError(resp));
}

export async function fetchDocumentChunks(docId: string): Promise<DocumentChunk[]> {
  const resp = await fetch(`${API_BASE}/api/documents/${encodeURIComponent(docId)}/chunks`, {
    cache: "no-store",
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function runAgentQuery(payload: {
  query: string;
  mode: WorkflowMode;
  doc_ids?: string[] | null;
  top_k?: number;
  extraction_schema?: Record<string, unknown> | null;
  thread_id?: string | null;
}): Promise<QueryResponse> {
  const resp = await fetch(`${API_BASE}/api/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function runAgentQueryStream(
  payload: {
    query: string;
    mode: WorkflowMode;
    doc_ids?: string[] | null;
    top_k?: number;
    extraction_schema?: Record<string, unknown> | null;
    thread_id?: string | null;
  },
  onToken: (partialAnswer: string) => void
): Promise<QueryResponse> {
  const resp = await fetch(`${API_BASE}/api/query/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok || !resp.body) throw new Error(await parseError(resp));

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let accumulated = "";
  let finalResponse: QueryResponse | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      const lines = frame.split("\n");
      const eventLine = lines.find((l) => l.startsWith("event: "));
      const dataLine = lines.find((l) => l.startsWith("data: "));
      if (!eventLine || !dataLine) continue;
      const evt = eventLine.slice(7).trim();
      const rawData = dataLine.slice(6);
      if (evt === "token") {
        const parsed = JSON.parse(rawData) as { text?: string };
        accumulated += parsed.text ?? "";
        onToken(accumulated);
      } else if (evt === "done") {
        finalResponse = JSON.parse(rawData) as QueryResponse;
      }
    }
  }
  if (!finalResponse) {
    throw new Error("Stream ended without a final response.");
  }
  return finalResponse;
}
