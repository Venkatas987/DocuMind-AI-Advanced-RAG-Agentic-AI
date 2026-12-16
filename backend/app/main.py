from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_chat import router as chat_router
from app.api.routes_documents import router as documents_router
from app.api.routes_health import router as health_router
from app.config import get_settings
from app.retrieval.vector_store import clear_vector_store_cache


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    _ = settings.resolved_storage_dir
    if settings.qdrant_mode == "local":
        _ = settings.resolved_qdrant_path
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
