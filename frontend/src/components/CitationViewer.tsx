"use client";

import { ChevronLeft, ChevronRight, Eye, FileSearch, Layers } from "lucide-react";
import type { Citation, DocumentRecord } from "@/types/documind";

interface CitationViewerProps {
  activeCitation: Citation | null;
  activeDocument: DocumentRecord | null;
  activePage: number;
  onChangePage: (page: number) => void;
}

const ELEMENT_BADGES: Record<string, string> = {
  text: "bg-slate-800 text-slate-200 border-slate-700",
  table: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  chart: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  ocr: "bg-amber-500/15 text-amber-300 border-amber-500/30",
};

export function CitationViewer({
  activeCitation,
  activeDocument,
  activePage,
  onChangePage,
}: CitationViewerProps) {
  const API_BASE = process.env.NEXT_PUBLIC_API_URL || "";
  const docId = activeCitation?.doc_id ?? activeDocument?.doc_id;
  const docName = activeCitation?.doc_name ?? activeDocument?.filename;
  const totalPages = activeDocument?.page_count ?? 1;
  const currentPage = activePage || activeCitation?.page_number || 1;
  const imageUrl = docId ? `${API_BASE}/api/documents/${docId}/pages/${currentPage}/image` : null;

  const showBbox =
    activeCitation &&
    activeCitation.bbox &&
    activeCitation.page_number === currentPage &&
    activeCitation.doc_id === docId;

  return (
    <aside className="flex h-full flex-col border-l border-slate-800/80 bg-slate-950/70">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-3">
        <div className="min-w-0">
          <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Eye className="h-3.5 w-3.5 text-indigo-400" />
            Page Citation Viewer
          </div>
          {docName && (
            <p className="mt-0.5 truncate text-xs font-medium text-slate-200">{docName}</p>
          )}
        </div>

        {docId && (
          <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900 px-1.5 py-1">
            <button
              type="button"
              disabled={currentPage <= 1}
              onClick={() => onChangePage(currentPage - 1)}
              className="rounded p-0.5 text-slate-400 hover:text-white disabled:opacity-30"
              title="Previous page"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <span className="px-1.5 text-[11px] font-medium text-slate-300">
              {currentPage} / {totalPages}
            </span>
            <button
              type="button"
              disabled={currentPage >= totalPages}
              onClick={() => onChangePage(currentPage + 1)}
              className="rounded p-0.5 text-slate-400 hover:text-white disabled:opacity-30"
              title="Next page"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>
        )}
      </div>

      {/* Main Viewer */}
      {!imageUrl ? (
        <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
          <FileSearch className="h-9 w-9 text-slate-700" />
          <p className="mt-3 text-sm font-medium text-slate-300">
            Inspect Page-Level Grounding
          </p>
          <p className="mt-1 max-w-xs text-xs text-slate-500">
            Click any citation badge in an answer or select a document on the left to inspect
            the rendered page, bounding box region, and extracted table or OCR text.
          </p>
        </div>
      ) : (
        <div className="flex flex-1 flex-col overflow-y-auto p-3">
          {/* Rendered Page Image with Bounding Box Highlight */}
          <div className="relative overflow-hidden rounded-xl border border-slate-800 bg-white shadow-lg">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={imageUrl}
              alt={`${docName} page ${currentPage}`}
              className="block h-auto w-full select-none"
            />
            {showBbox && activeCitation?.bbox && (
              <div
                className="pointer-events-none absolute rounded border-2 border-indigo-500 bg-indigo-500/15 shadow-[0_0_0_9999px_rgba(15,23,42,0.12)] transition-all"
                style={{
                  left: `${activeCitation.bbox.left * 100}%`,
                  top: `${activeCitation.bbox.top * 100}%`,
                  width: `${Math.max(0.04, activeCitation.bbox.right - activeCitation.bbox.left) * 100}%`,
                  height: `${Math.max(0.03, activeCitation.bbox.bottom - activeCitation.bbox.top) * 100}%`,
                }}
              />
            )}
          </div>

          {/* Thumbnail Strip */}
          {activeDocument && activeDocument.pages.length > 1 && (
            <div className="mt-3 flex gap-2 overflow-x-auto pb-1">
              {activeDocument.pages.map((p) => (
                <button
                  key={p.page_number}
                  type="button"
                  onClick={() => onChangePage(p.page_number)}
                  className={`relative shrink-0 overflow-hidden rounded-md border transition ${
                    p.page_number === currentPage
                      ? "border-indigo-400 ring-2 ring-indigo-500/30"
                      : "border-slate-800 opacity-70 hover:opacity-100"
                  }`}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={`${API_BASE}${p.image_url}`}
                    alt={`Thumb p.${p.page_number}`}
                    className="h-16 w-12 object-cover bg-white"
                  />
                  <span className="absolute bottom-0 right-0 rounded-tl bg-slate-950/85 px-1 text-[9px] font-semibold text-slate-200">
                    {p.page_number}
                  </span>
                </button>
              ))}
            </div>
          )}

          {/* Active Citation Snippet & Scores */}
          {activeCitation && (
            <div className="mt-3 rounded-xl border border-slate-800 bg-slate-900/70 p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 text-[11px] font-semibold text-indigo-300">
                    [{activeCitation.citation_index}]
                  </span>
                  <span
                    className={`rounded border px-1.5 py-0.5 text-[10px] font-medium uppercase ${
                      ELEMENT_BADGES[activeCitation.element_type] || ELEMENT_BADGES.text
                    }`}
                  >
                    {activeCitation.element_type}
                  </span>
                  <span className="text-[11px] text-slate-400">
                    Page {activeCitation.page_number}
                  </span>
                </div>
                <span className="text-[11px] font-mono text-slate-400">
                  score {activeCitation.score.toFixed(3)}
                </span>
              </div>

              {activeCitation.section && (
                <div className="mt-2 flex items-center gap-1 text-[11px] font-medium text-slate-300">
                  <Layers className="h-3 w-3 text-slate-500" />
                  {activeCitation.section}
                </div>
              )}

              <pre className="mt-2 max-h-48 overflow-y-auto whitespace-pre-wrap rounded-lg bg-slate-950/80 p-2.5 font-sans text-xs leading-relaxed text-slate-300">
                {activeCitation.snippet}
              </pre>
            </div>
          )}
        </div>
      )}
    </aside>
  );
}
