"""Run the 60-pair multimodal evaluation benchmark comparing Baseline, Hybrid, and Hybrid+Reranker."""

import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.evaluation.runner import run_ab_benchmark
from app.ingestion.pipeline import ingest_document_file
from app.llm import LLMService
from app.retrieval.vector_store import clear_vector_store_cache, get_vector_store
from app.storage.manifest import DocumentStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DocuMind AI Retrieval & RAGAS Benchmark")
    parser.add_argument("--output-dir", default="eval_results", help="Directory for CSV/JSON outputs")
    parser.add_argument("--skip-ragas", action="store_true", help="Skip RAGAS LLM-as-judge evaluation")
    parser.add_argument("--max-ragas", type=int, default=10, help="Max samples for RAGAS pass")
    args = parser.parse_args()

    settings = get_settings()
    store = DocumentStore(settings.resolved_storage_dir)
    vector_store = get_vector_store(settings)
    llm_service = LLMService(settings)

    sample_dir = Path(__file__).resolve().parents[2] / "data" / "sample_docs"
    target_names = [
        "Acme_Q3_2026_Financial_Performance.pdf",
        "Acme_Q4_2026_Strategic_Outlook_Scanned.pdf",
        "03_Enterprise_AI_Procurement_Policy.docx",
        "04_RAG_Incident_Runbook.txt",
        "05_Architecture_Decision_Record.md",
        "06_Customer_Onboarding_Checklist.docx",
    ]

    try:
        existing = {d.filename for d in store.list_documents()}
        for name in target_names:
            doc_path = sample_dir / name
            if not doc_path.exists() or name in existing:
                continue
            print(f"Ingesting {name}...")
            ingest_document_file(
                source_bytes=doc_path.read_bytes(),
                filename=name,
                settings=settings,
                store=store,
                vector_store=vector_store,
                llm_service=llm_service,
            )

        result = run_ab_benchmark(
            settings=settings,
            vector_store=vector_store,
            llm_service=llm_service,
            output_dir=Path(args.output_dir),
            run_ragas=not args.skip_ragas,
            max_ragas_samples=args.max_ragas,
        )
        print(json.dumps(result, indent=2))
    finally:
        clear_vector_store_cache()


if __name__ == "__main__":
    main()
