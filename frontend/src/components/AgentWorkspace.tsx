"use client";

import { useState } from "react";
import {
  Bot,
  ChevronDown,
  ChevronRight,
  GitBranch,
  Loader2,
  Send,
  Sparkles,
  AlertTriangle,
} from "lucide-react";
import type { Citation, QueryResponse, WorkflowMode } from "@/types/documind";

export interface ConversationTurn {
  id: string;
  query: string;
  mode: WorkflowMode;
  response: QueryResponse;
}

interface AgentWorkspaceProps {
  turns: ConversationTurn[];
  isQuerying: boolean;
  hasDocuments: boolean;
  onSubmitQuery: (params: {
    query: string;
    mode: WorkflowMode;
    extractionSchema?: Record<string, unknown> | null;
  }) => Promise<void>;
  onSelectCitation: (citation: Citation) => void;
}

const MODES: { id: WorkflowMode; label: string }[] = [
  { id: "auto", label: "Auto" },
  { id: "qa", label: "Q&A" },
  { id: "summarize", label: "Summarize" },
  { id: "extract", label: "Extract JSON" },
  { id: "compare", label: "Compare" },
];

const STARTER_PROMPTS: Record<WorkflowMode, string[]> = {
  auto: [
    "What was AI Inference API revenue and YoY growth in Q3 2026?",
    "Compare Q3 2026 actuals against Q4 2026 guidance",
  ],
  qa: [
    "What is the approved Q4 GPU cluster expansion budget and how many H200 GPUs are targeted?",
    "When does the SOC 2 Type II audit conclude?",
  ],
  summarize: [
    "Provide an executive summary of Q3 financial performance and Q4 strategic priorities",
  ],
  extract: [
    "Extract consolidated revenue, operating margin, GPU CapEx, and compliance dates",
  ],
  compare: [
    "Compare Q3 2026 actuals vs Q4 2026 targets across segments and margins",
  ],
};

const DEFAULT_SCHEMA_TEXT = JSON.stringify(
  {
    reporting_period: "string",
    consolidated_revenue: "string",
    operating_margin: "string",
    gpu_capex_budget: "string",
    compliance_milestones: ["string"],
  },
  null,
  2
);

export function AgentWorkspace({
  turns,
  isQuerying,
  hasDocuments,
  onSubmitQuery,
  onSelectCitation,
}: AgentWorkspaceProps) {
  const [mode, setMode] = useState<WorkflowMode>("auto");
  const [query, setQuery] = useState("");
  const [schemaText, setSchemaText] = useState(DEFAULT_SCHEMA_TEXT);
  const [schemaError, setSchemaError] = useState<string | null>(null);
  const [openTraces, setOpenTraces] = useState<Record<string, boolean>>({});

  const handleSubmit = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const trimmed = query.trim();
    if (!trimmed || isQuerying) return;

    let parsedSchema: Record<string, unknown> | null = null;
    if (mode === "extract") {
      try {
        parsedSchema = JSON.parse(schemaText);
        setSchemaError(null);
      } catch {
        setSchemaError("Invalid JSON schema. Fix syntax before running extraction.");
        return;
      }
    }

    await onSubmitQuery({
      query: trimmed,
      mode,
      extractionSchema: parsedSchema,
    });
    setQuery("");
  };

  return (
    <main className="flex h-full flex-col bg-slate-950/30">
      {/* Mode Selector Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-5 py-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => setMode(m.id)}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                mode === m.id
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
        <span className="text-[11px] text-slate-500">
          Hybrid Qdrant (Dense + BM25) · Reranked · LangGraph
        </span>
      </div>

      {/* Extract Schema Editor */}
      {mode === "extract" && (
        <div className="border-b border-slate-800/80 bg-slate-900/50 px-5 py-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-300">
              Target Extraction JSON Schema
            </span>
            {schemaError && <span className="text-xs text-rose-400">{schemaError}</span>}
          </div>
          <textarea
            id="extraction-schema"
            name="extraction_schema"
            value={schemaText}
            onChange={(e) => setSchemaText(e.target.value)}
            rows={4}
            className="mt-1.5 w-full rounded-lg border border-slate-800 bg-slate-950 p-2.5 font-mono text-xs text-indigo-200 focus:border-indigo-500 focus:outline-none"
          />
        </div>
      )}

      {/* Conversation / Output Feed */}
      <div className="flex-1 overflow-y-auto px-5 py-5">
        {turns.length === 0 ? (
          <div className="mx-auto mt-10 max-w-xl text-center">
            <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-2xl border border-indigo-500/30 bg-indigo-500/10">
              <Bot className="h-5 w-5 text-indigo-400" />
            </div>
            <h1 className="mt-4 text-lg font-semibold text-slate-100">
              Ask, Summarize, Extract, or Compare
            </h1>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
              DocuMind AI parses PDFs, tables, charts, and scanned documents with Docling & OCR,
              retrieves evidence via Qdrant Hybrid Search + Reranking, and grounds every claim with
              verifiable page-level citations.
            </p>

            <div className="mt-6 flex flex-wrap justify-center gap-2">
              {STARTER_PROMPTS[mode].map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => setQuery(prompt)}
                  className="inline-flex items-center gap-1.5 rounded-full border border-slate-800 bg-slate-900/70 px-3.5 py-1.5 text-left text-xs text-slate-300 transition hover:border-indigo-500/40 hover:bg-slate-900"
                >
                  <Sparkles className="h-3 w-3 shrink-0 text-indigo-400" />
                  <span>{prompt}</span>
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-6">
            {turns.map((turn) => {
              const traceOpen = Boolean(openTraces[turn.id]);
              return (
                <div key={turn.id} className="space-y-3">
                  {/* User Query Bubble */}
                  <div className="flex justify-end">
                    <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-indigo-600/90 px-4 py-2.5 text-sm text-white shadow">
                      {turn.query}
                    </div>
                  </div>

                  {/* Agent Response Card */}
                  <div className="rounded-2xl border border-slate-800/90 bg-slate-900/60 p-4 shadow-sm">
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="rounded-md bg-indigo-500/15 px-2 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-indigo-300">
                          {turn.response.mode_executed}
                        </span>
                        {Boolean(turn.response.retrieval_stats?.reranker_backend) && (
                          <span className="text-[11px] text-slate-500">
                            reranker: {String(turn.response.retrieval_stats.reranker_backend)}
                          </span>
                        )}
                      </div>
                      <span className="text-[11px] text-slate-500">
                        {turn.response.citations.length} page citation(s)
                      </span>
                    </div>

                    {turn.response.warnings.length > 0 && (
                      <div className="mb-3 flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                        <span>{turn.response.warnings.join(" ")}</span>
                      </div>
                    )}

                    <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-200">
                      {turn.response.answer}
                    </div>

                    {/* Structured Extraction Output */}
                    {turn.response.structured_data && (
                      <div className="mt-3 rounded-xl border border-slate-800 bg-slate-950 p-3">
                        <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                          Extracted JSON
                        </p>
                        <pre className="max-h-72 overflow-auto text-xs text-emerald-300">
                          {JSON.stringify(turn.response.structured_data, null, 2)}
                        </pre>
                      </div>
                    )}

                    {/* Multi-Document Comparison Matrix */}
                    {turn.response.comparison_matrix &&
                      turn.response.comparison_matrix.length > 0 && (
                        <div className="mt-3 overflow-x-auto rounded-xl border border-slate-800">
                          <table className="w-full text-left text-xs">
                            <thead className="bg-slate-950 text-slate-400">
                              <tr>
                                <th className="px-3 py-2 font-semibold">Criterion</th>
                                {Object.keys(turn.response.comparison_matrix[0].values).map(
                                  (docKey) => (
                                    <th key={docKey} className="px-3 py-2 font-semibold">
                                      {docKey}
                                    </th>
                                  )
                                )}
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-800/80 bg-slate-900/40">
                              {turn.response.comparison_matrix.map((row, rIdx) => (
                                <tr key={rIdx}>
                                  <td className="px-3 py-2 font-medium text-slate-200">
                                    {row.criterion}
                                  </td>
                                  {Object.entries(row.values).map(([k, val]) => (
                                    <td key={k} className="px-3 py-2 text-slate-300">
                                      {val}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}

                    {/* Clickable Page-Level Citation Chips */}
                    {turn.response.citations.length > 0 && (
                      <div className="mt-3 border-t border-slate-800/80 pt-3">
                        <p className="mb-1.5 text-[11px] font-medium text-slate-400">
                          Sources (click to inspect page):
                        </p>
                        <div className="flex flex-wrap gap-1.5">
                          {turn.response.citations.map((c) => (
                            <button
                              key={`${c.chunk_id}-${c.citation_index}`}
                              type="button"
                              onClick={() => onSelectCitation(c)}
                              className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-1 text-xs font-medium text-indigo-200 transition hover:border-indigo-400 hover:bg-indigo-500/20"
                            >
                              <span className="font-semibold text-indigo-300">
                                [{c.citation_index}]
                              </span>
                              <span className="max-w-[160px] truncate">{c.doc_name}</span>
                              <span className="text-indigo-300/80">p.{c.page_number}</span>
                              {c.element_type !== "text" && (
                                <span className="rounded bg-slate-950/60 px-1 text-[10px] uppercase text-slate-300">
                                  {c.element_type}
                                </span>
                              )}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Collapsible LangGraph Trace */}
                    {turn.response.agent_trace.length > 0 && (
                      <div className="mt-3 border-t border-slate-800/60 pt-2">
                        <button
                          type="button"
                          onClick={() =>
                            setOpenTraces((prev) => ({ ...prev, [turn.id]: !traceOpen }))
                          }
                          className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-400 hover:text-slate-200"
                        >
                          {traceOpen ? (
                            <ChevronDown className="h-3.5 w-3.5" />
                          ) : (
                            <ChevronRight className="h-3.5 w-3.5" />
                          )}
                          <GitBranch className="h-3 w-3" />
                          LangGraph Trace ({turn.response.agent_trace.length} steps)
                        </button>
                        {traceOpen && (
                          <div className="mt-2 space-y-1.5 rounded-lg bg-slate-950/80 p-2.5">
                            {turn.response.agent_trace.map((step, idx) => (
                              <div
                                key={`${step.node}-${idx}`}
                                className="flex items-start justify-between gap-3 text-[11px]"
                              >
                                <div>
                                  <span className="font-mono font-semibold text-indigo-300">
                                    {step.node}
                                  </span>
                                  <span className="ml-2 text-slate-300">{step.summary}</span>
                                </div>
                                <span className="shrink-0 font-mono text-slate-500">
                                  {step.duration_ms.toFixed(1)}ms
                                </span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Query Input Footer */}
      <form
        onSubmit={(e) => void handleSubmit(e)}
        className="border-t border-slate-800/80 bg-slate-950/60 p-4"
      >
        <div className="mx-auto flex max-w-3xl items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/90 px-3 py-2 focus-within:border-indigo-500">
          <input
            id="query-input"
            name="query"
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={
              hasDocuments
                ? "Ask a question, request a summary, extract JSON, or compare documents..."
                : "Upload a document or click 'Load Sample Multimodal Docs' to begin..."
            }
            className="flex-1 bg-transparent text-sm text-slate-100 placeholder-slate-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={isQuerying || !query.trim()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-40"
          >
            {isQuerying ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Send className="h-3.5 w-3.5" />
            )}
            Run
          </button>
        </div>
      </form>
    </main>
  );
}
