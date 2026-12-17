"""Build a small pre-indexed demo dataset (shareable docs only) for Hugging Face Spaces."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.ingestion.pipeline import ingest_document_file  # noqa: E402
from app.ingestion.sample_docs import generate_sample_corpus  # noqa: E402
from app.llm import LLMService  # noqa: E402
from app.retrieval.vector_store import clear_vector_store_cache, get_vector_store  # noqa: E402
from app.storage.manifest import DocumentStore  # noqa: E402

OUT_ROOT = REPO_ROOT / "deploy" / "huggingface" / "preindexed_data"


def main() -> None:
    clear_vector_store_cache()
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    storage_dir = OUT_ROOT / "storage"
    qdrant_dir = OUT_ROOT / "qdrant"
    storage_dir.mkdir(parents=True, exist_ok=True)
    qdrant_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings(
        qdrant_mode="local",
        qdrant_path=str(qdrant_dir),
        storage_dir=str(storage_dir),
        chunk_size=600,
        chunk_overlap=100,
        vision_chart_enrichment=False,
        ocr_enabled=True,
    )
    store = DocumentStore(storage_dir)
    vs = get_vector_store(settings)
    llm = LLMService(settings)

    # 1. Generate synthetic multimodal PDFs (MIT, project-owned)
    tmp_samples = OUT_ROOT / "_tmp_samples"
    sample_pdfs = generate_sample_corpus(tmp_samples)

    # 2. Add safe project-authored TXT & MD docs
    shareable_files = [
        *sample_pdfs,
        REPO_ROOT / "data" / "sample_docs" / "04_RAG_Incident_Runbook.txt",
        REPO_ROOT / "data" / "sample_docs" / "05_Architecture_Decision_Record.md",
    ]
    for path in shareable_files:
        if not path.exists():
            continue
        rec = ingest_document_file(
            source_bytes=path.read_bytes(),
            filename=path.name,
            settings=settings,
            store=store,
            vector_store=vs,
            llm_service=llm,
        )
        print(f"Pre-indexed {rec.filename}: {rec.page_count}p, {rec.chunk_count} chunks")

    shutil.rmtree(tmp_samples, ignore_errors=True)
    clear_vector_store_cache()
    print(f"Pre-indexed demo data ready at {OUT_ROOT}")


if __name__ == "__main__":
    main()
