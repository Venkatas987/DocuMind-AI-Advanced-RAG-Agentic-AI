import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_chat import router as chat_router
from app.api.routes_documents import router as documents_router
from app.api.routes_health import router as health_router
from app.config import get_settings
from app.retrieval.vector_store import clear_vector_store_cache

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    _ = settings.resolved_storage_dir
    if settings.qdrant_mode == "local":
        _ = settings.resolved_qdrant_path
    if settings.auto_seed_sample_docs:
        try:
            import shutil

            from app.ingestion.pipeline import ingest_document_file
            from app.ingestion.sample_docs import generate_sample_corpus
            from app.llm import LLMService
            from app.retrieval.vector_store import get_vector_store
            from app.storage.manifest import DocumentStore

            store = DocumentStore(settings.resolved_storage_dir)
            if not store.list_documents():
                vs = get_vector_store(settings)
                llm = LLMService(settings)
                pre_dir = Path(settings.preindexed_storage_dir) if settings.preindexed_storage_dir else None
                if pre_dir and pre_dir.exists():
                    for doc_dir in pre_dir.iterdir():
                        if doc_dir.is_dir() and (doc_dir / "manifest.json").exists():
                            shutil.copytree(doc_dir, Path(settings.resolved_storage_dir) / doc_dir.name, dirs_exist_ok=True)
                    for rec in store.list_documents():
                        chunks = store.get_chunks(rec.doc_id)
                        vecs = llm.embed_texts([f"{c.section}\n{c.content}".strip() for c in chunks]) if chunks and llm.embeddings_ready else None
                        vs.upsert_chunks(chunks, dense_vectors=vecs)
                    logger.info("Loaded pre-indexed demo corpus without running Docling.")
                else:
                    sample_dir = Path(settings.resolved_storage_dir) / "_demo_corpus"
                    for pdf_path in generate_sample_corpus(sample_dir):
                        ingest_document_file(
                            source_bytes=pdf_path.read_bytes(),
                            filename=pdf_path.name,
                            settings=settings,
                            store=store,
                            vector_store=vs,
                            llm_service=llm,
                        )
                    logger.info("Auto-seeded sample corpus for public demo startup.")
        except Exception as exc:
            logger.warning("Auto-seed on startup failed (%s): %s", type(exc).__name__, exc)
    try:
        yield
    finally:
        clear_vector_store_cache()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="DocuMind AI",
        description="Multimodal RAG & Agentic AI Platform (Docling, Qdrant, LangGraph, Gemini)",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(documents_router)
    app.include_router(chat_router)
    return app


app = create_app()
