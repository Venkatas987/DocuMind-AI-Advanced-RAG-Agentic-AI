from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env files."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini API configuration (free tier via Google AI Studio)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_vision_model: str = "gemini-3.5-flash-lite"
    gemini_max_retries: int = 3
    gemini_retry_delay_seconds: float = 4.0

    # Local embeddings configuration (free, runs locally via sentence-transformers)
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384
    local_embeddings_enabled: bool = True

    # Qdrant configuration
    qdrant_mode: Literal["local", "remote"] = "local"
    qdrant_path: str = "./data/qdrant"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "documind_chunks"

    # Storage & ingestion
    storage_dir: str = "./data/storage"
    max_upload_mb: int = 50
    ocr_enabled: bool = True
    vision_chart_enrichment: bool = True
    reranker_backend: Literal["auto", "flashrank", "heuristic", "none"] = "auto"

    # Public demo guardrails (used on Hugging Face Spaces)
    public_demo_mode: bool = False
    auto_seed_sample_docs: bool = False
    preindexed_storage_dir: str = ""
    allow_public_uploads: bool = True
    gemini_daily_cap: int = 300

    # Chunking & retrieval defaults (tuned on dev split, n=51)
    chunk_size: int = 600
    chunk_overlap: int = 100
    hybrid_prefetch_limit: int = 24

    # API CORS
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key.strip())

    @property
    def resolved_storage_dir(self) -> Path:
        path = Path(self.storage_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def resolved_qdrant_path(self) -> Path:
        path = Path(self.qdrant_path)
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache
def get_settings() -> Settings:
    return Settings()
