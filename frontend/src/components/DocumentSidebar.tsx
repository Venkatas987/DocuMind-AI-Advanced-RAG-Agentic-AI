"use client";

import { useRef, useState } from "react";
import {
  FileText,
  Sparkles,
  Trash2,
  Upload,
  CheckSquare,
  Square,
  Table2,
  BarChart3,
  ScanText,
  Loader2,
} from "lucide-react";
import type { DocumentRecord, HealthResponse } from "@/types/documind";

interface DocumentSidebarProps {
  documents: DocumentRecord[];
  selectedDocIds: string[];
  onToggleDoc: (docId: string) => void;
  onSelectAllDocs: () => void;
  onUploadFile: (file: File) => Promise<void>;
  onSeedDemo: () => Promise<void>;
  onDeleteDoc: (docId: string) => Promise<void>;
  onInspectDoc: (doc: DocumentRecord) => void;
  isUploading: boolean;
  isSeeding: boolean;
  health: HealthResponse | null;
}

export function DocumentSidebar({
  documents,
  selectedDocIds,
  onToggleDoc,
  onSelectAllDocs,
  onUploadFile,
  onSeedDemo,
  onDeleteDoc,
  onInspectDoc,
  isUploading,
  isSeeding,
  health,
}: DocumentSidebarProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragActive, setDragActive] = useState(false);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    await onUploadFile(files[0]);
  };

  return (
    <aside className="flex h-full flex-col border-r border-slate-800/80 bg-slate-950/70">
      <div className="border-b border-slate-800/80 p-4">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Document Library
          </h2>
          <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-slate-300">
            {documents.length}
          </span>
        </div>

        {/* Drag and drop uploader */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={async (e) => {
            e.preventDefault();
            setDragActive(false);
            await handleFiles(e.dataTransfer.files);
          }}
          onClick={() => !isUploading && inputRef.current?.click()}
          className={`mt-3 flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed p-4 text-center transition ${
            dragActive
              ? "border-indigo-400 bg-indigo-500/10"
              : "border-slate-700/80 bg-slate-900/50 hover:border-slate-600 hover:bg-slate-900"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".pdf,.docx,.pptx,.md,.txt,.html,.png,.jpg,.jpeg,.webp,.tif,.tiff"
            className="hidden"
            onChange={(e) => {
              void handleFiles(e.target.files);
              e.target.value = "";
            }}
          />
          {isUploading ? (
            <Loader2 className="h-5 w-5 animate-spin text-indigo-400" />
          ) : (
            <Upload className="h-5 w-5 text-indigo-400" />
          )}
          <p className="mt-2 text-xs font-medium text-slate-200">
            {isUploading ? "Parsing with Docling & OCR..." : "Upload PDF, DOCX, TXT, or Scan"}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500">
            Tables, charts & scanned pages supported
          </p>
        </div>

        <button
          type="button"
          onClick={() => void onSeedDemo()}
          disabled={isSeeding || isUploading}
          className="mt-2.5 flex w-full items-center justify-center gap-1.5 rounded-lg border border-indigo-500/30 bg-indigo-500/10 px-3 py-2 text-xs font-medium text-indigo-300 transition hover:bg-indigo-500/20 disabled:opacity-50"
        >
          {isSeeding ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Sparkles className="h-3.5 w-3.5" />
          )}
          {isSeeding ? "Generating Sample PDFs..." : "Load Sample Multimodal Docs"}
        </button>
      </div>

      {/* Document List */}
      <div className="flex-1 overflow-y-auto p-3">
        {documents.length > 0 && (
          <div className="mb-2 flex items-center justify-between px-1">
            <span className="text-[11px] text-slate-500">
              {selectedDocIds.length === 0
                ? "Searching all docs"
                : `${selectedDocIds.length} selected`}
            </span>
            {selectedDocIds.length > 0 && (
              <button
                type="button"
                onClick={onSelectAllDocs}
                className="text-[11px] font-medium text-indigo-400 hover:text-indigo-300"
              >
                Use all
              </button>
            )}
          </div>
        )}

        {documents.length === 0 ? (
          <div className="rounded-xl border border-slate-800/70 bg-slate-900/30 p-4 text-center">
            <FileText className="mx-auto h-6 w-6 text-slate-600" />
            <p className="mt-2 text-xs text-slate-400">
              No documents indexed yet. Upload a file or load the sample multimodal reports.
            </p>
          </div>
        ) : (
          <ul className="space-y-2">
            {documents.map((doc) => {
              const isSelected = selectedDocIds.includes(doc.doc_id);
              return (
                <li
                  key={doc.doc_id}
                  className={`group rounded-xl border p-2.5 transition ${
                    isSelected
                      ? "border-indigo-500/50 bg-indigo-500/10"
                      : "border-slate-800/80 bg-slate-900/40 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-start gap-2">
                    <button
                      type="button"
                      onClick={() => onToggleDoc(doc.doc_id)}
                      className="mt-0.5 text-slate-400 hover:text-indigo-300"
                      title="Include in query scope"
                    >
                      {isSelected ? (
                        <CheckSquare className="h-4 w-4 text-indigo-400" />
                      ) : (
                        <Square className="h-4 w-4" />
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={() => onInspectDoc(doc)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <p className="truncate text-xs font-medium text-slate-100">
                        {doc.filename}
                      </p>
                      <p className="mt-0.5 text-[11px] text-slate-400">
                        {doc.page_count}p · {doc.chunk_count} chunks
                      </p>
                      <div className="mt-1.5 flex flex-wrap gap-1">
                        {doc.table_count > 0 && (
                          <span className="inline-flex items-center gap-1 rounded bg-emerald-500/10 px-1.5 py-0.5 text-[10px] text-emerald-300">
                            <Table2 className="h-2.5 w-2.5" />
                            {doc.table_count} tbl
                          </span>
                        )}
                        {doc.chart_count > 0 && (
                          <span className="inline-flex items-center gap-1 rounded bg-sky-500/10 px-1.5 py-0.5 text-[10px] text-sky-300">
                            <BarChart3 className="h-2.5 w-2.5" />
                            {doc.chart_count} fig
                          </span>
                        )}
                        {doc.ocr_page_count > 0 && (
                          <span className="inline-flex items-center gap-1 rounded bg-amber-500/10 px-1.5 py-0.5 text-[10px] text-amber-300">
                            <ScanText className="h-2.5 w-2.5" />
                            {doc.ocr_page_count} ocr
                          </span>
                        )}
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => void onDeleteDoc(doc.doc_id)}
                      className="rounded p-1 text-slate-500 opacity-100 transition hover:bg-rose-500/10 hover:text-rose-400 sm:opacity-0 sm:group-hover:opacity-100"
                      aria-label="Delete document"
                      title="Delete document"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      {/* System Status Footer */}
      {health && (
        <div className="border-t border-slate-800/80 p-3 text-[11px] text-slate-400">
          <div className="flex items-center justify-between">
            <span>Qdrant ({health.qdrant_mode})</span>
            <span className={health.qdrant_connected ? "text-emerald-400" : "text-rose-400"}>
              {health.qdrant_connected ? `${health.collection_points} pts` : "offline"}
            </span>
          </div>
          <div className="mt-1 flex items-center justify-between text-[10px] text-slate-500">
            <span>p50: {health.p50_query_ms ?? 0}ms · err: {((health.error_rate ?? 0) * 100).toFixed(1)}%</span>
            <span>vision err: {health.chart_vision_errors ?? 0}</span>
          </div>
          <div className="mt-1 flex items-center justify-between">
            <span>Gemini API</span>
            <span className={health.gemini_configured ? "text-emerald-400" : "text-amber-400"}>
              {health.gemini_configured ? "connected" : "extractive fallback"}
            </span>
          </div>
        </div>
      )}
    </aside>
  );
}
