"use client";

import { useCallback, useEffect, useState } from "react";
import { Cpu, FileText, Eye, MessageSquare, AlertCircle } from "lucide-react";
import { AgentWorkspace, type ConversationTurn } from "@/components/AgentWorkspace";
import { CitationViewer } from "@/components/CitationViewer";
import { DocumentSidebar } from "@/components/DocumentSidebar";
import {
  deleteDocument,
  fetchDocuments,
  fetchHealth,
  runAgentQueryStream,
  seedDemoDocuments,
  uploadDocument,
} from "@/lib/api";
import type { Citation, DocumentRecord, HealthResponse, WorkflowMode } from "@/types/documind";

export default function HomePage() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [turns, setTurns] = useState<ConversationTurn[]>([]);
  const [isUploading, setIsUploading] = useState(false);
  const [isSeeding, setIsSeeding] = useState(false);
  const [isQuerying, setIsQuerying] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [activeDocument, setActiveDocument] = useState<DocumentRecord | null>(null);
  const [activePage, setActivePage] = useState<number>(1);
  const [mobileTab, setMobileTab] = useState<"docs" | "chat" | "viewer">("chat");

  const refreshState = useCallback(async () => {
    try {
      const [docs, h] = await Promise.all([fetchDocuments(), fetchHealth()]);
      setDocuments(docs);
      setHealth(h);
      if (docs.length > 0 && !activeDocument) {
        setActiveDocument(docs[0]);
        setActivePage(1);
      }
    } catch (err) {
      setErrorBanner(
        err instanceof Error ? err.message : "Could not connect to DocuMind AI backend."
      );
    }
  }, [activeDocument]);

  useEffect(() => {
    void refreshState();
  }, [refreshState]);

  const handleUpload = async (file: File) => {
    setErrorBanner(null);
    setIsUploading(true);
    try {
      const created = await uploadDocument(file);
      await refreshState();
      setActiveDocument(created);
      setActiveCitation(null);
      setActivePage(1);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setIsUploading(false);
    }
  };

  const handleSeedDemo = async () => {
    setErrorBanner(null);
    setIsSeeding(true);
    try {
      const seeded = await seedDemoDocuments();
      await refreshState();
      if (seeded.length > 0) {
        setActiveDocument(seeded[0]);
        setActiveCitation(null);
        setActivePage(1);
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to load sample docs.");
    } finally {
      setIsSeeding(false);
    }
  };

  const handleDelete = async (docId: string) => {
    setErrorBanner(null);
    try {
      await deleteDocument(docId);
      setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
      if (activeDocument?.doc_id === docId) {
        setActiveDocument(null);
        setActiveCitation(null);
      }
      await refreshState();
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to delete document.");
    }
  };

  const handleQuery = async (params: {
    query: string;
    mode: WorkflowMode;
    extractionSchema?: Record<string, unknown> | null;
  }) => {
    setErrorBanner(null);
    setIsQuerying(true);
    const turnId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    const placeholder: ConversationTurn = {
      id: turnId,
      query: params.query,
      mode: params.mode,
      response: {
        answer: "",
        mode_requested: params.mode,
        mode_executed: params.mode === "auto" ? "qa" : params.mode,
        citations: [],
        agent_trace: [],
        retrieval_stats: {},
        warnings: [],
      },
    };
    setTurns((prev) => [...prev, placeholder]);
    try {
      const response = await runAgentQueryStream(
        {
          query: params.query,
          mode: params.mode,
          doc_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
          extraction_schema: params.extractionSchema ?? null,
        },
        (partial) => {
          setTurns((prev) =>
            prev.map((t) =>
              t.id === turnId ? { ...t, response: { ...t.response, answer: partial } } : t
            )
          );
        }
      );
      setTurns((prev) => prev.map((t) => (t.id === turnId ? { ...t, response } : t)));
      if (response.citations.length > 0) {
        const first = response.citations[0];
        setActiveCitation(first);
        const matchingDoc = documents.find((d) => d.doc_id === first.doc_id) ?? null;
        setActiveDocument(matchingDoc);
        setActivePage(first.page_number);
      }
      void refreshState();
    } catch (err) {
      setTurns((prev) => prev.filter((t) => t.id !== turnId));
      setErrorBanner(err instanceof Error ? err.message : "Query execution failed.");
    } finally {
      setIsQuerying(false);
    }
  };

  const handleSelectCitation = (citation: Citation) => {
    setActiveCitation(citation);
    const matchingDoc = documents.find((d) => d.doc_id === citation.doc_id) ?? null;
    setActiveDocument(matchingDoc);
    setActivePage(citation.page_number);
    setMobileTab("viewer");
  };

  const handleInspectDoc = (doc: DocumentRecord) => {
    setActiveDocument(doc);
    setActiveCitation(null);
    setActivePage(1);
    setMobileTab("viewer");
  };

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[#090d16]">
      {/* Top Bar */}
      <header className="flex shrink-0 items-center justify-between border-b border-slate-800/80 bg-slate-950/90 px-4 py-2.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white shadow">
            <Cpu className="h-4 w-4" />
          </div>
          <div>
            <span className="text-sm font-semibold tracking-tight text-white">DocuMind AI</span>
            <span className="ml-2 hidden text-xs text-slate-400 sm:inline">
              Multimodal RAG & Agentic Workbench
            </span>
          </div>
        </div>

        {/* Mobile View Switcher */}
        <div className="flex items-center gap-1 lg:hidden">
          <button
            type="button"
            onClick={() => setMobileTab("docs")}
            className={`rounded-md p-1.5 text-xs ${
              mobileTab === "docs" ? "bg-indigo-600 text-white" : "text-slate-400"
            }`}
          >
            <FileText className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => setMobileTab("chat")}
            className={`rounded-md p-1.5 text-xs ${
              mobileTab === "chat" ? "bg-indigo-600 text-white" : "text-slate-400"
            }`}
          >
            <MessageSquare className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => setMobileTab("viewer")}
            className={`rounded-md p-1.5 text-xs ${
              mobileTab === "viewer" ? "bg-indigo-600 text-white" : "text-slate-400"
            }`}
          >
            <Eye className="h-4 w-4" />
          </button>
        </div>
      </header>

      {errorBanner && (
        <div className="flex items-center justify-between border-b border-rose-500/30 bg-rose-500/10 px-4 py-2 text-xs text-rose-200">
          <div className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            <span>{errorBanner}</span>
          </div>
          <button
            type="button"
            onClick={() => setErrorBanner(null)}
            className="text-rose-300 hover:text-white"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* 3-Pane Desktop Workbench / Responsive Mobile Tabs */}
      <div className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[290px_minmax(0,1fr)_390px]">
        <div className={`${mobileTab === "docs" ? "block" : "hidden"} min-h-0 lg:block`}>
          <DocumentSidebar
            documents={documents}
            selectedDocIds={selectedDocIds}
            onToggleDoc={(docId) =>
              setSelectedDocIds((prev) =>
                prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
              )
            }
            onSelectAllDocs={() => setSelectedDocIds([])}
            onUploadFile={handleUpload}
            onSeedDemo={handleSeedDemo}
            onDeleteDoc={handleDelete}
            onInspectDoc={handleInspectDoc}
            isUploading={isUploading}
            isSeeding={isSeeding}
            health={health}
          />
        </div>

        <div className={`${mobileTab === "chat" ? "block" : "hidden"} min-h-0 lg:block`}>
          <AgentWorkspace
            turns={turns}
            isQuerying={isQuerying}
            hasDocuments={documents.length > 0}
            onSubmitQuery={handleQuery}
            onSelectCitation={handleSelectCitation}
          />
        </div>

        <div className={`${mobileTab === "viewer" ? "block" : "hidden"} min-h-0 lg:block`}>
          <CitationViewer
            activeCitation={activeCitation}
            activeDocument={activeDocument}
            activePage={activePage}
            onChangePage={(p) => setActivePage(p)}
          />
        </div>
      </div>
    </div>
  );
}
