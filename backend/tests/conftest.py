import pytest

from app.config import Settings


@pytest.fixture
def tmp_settings(tmp_path) -> Settings:
    """Provide isolated Settings pointing at a temporary directory."""
    return Settings(
        gemini_api_key="",
        local_embeddings_enabled=False,
        qdrant_mode="local",
        qdrant_path=str(tmp_path / "qdrant"),
        storage_dir=str(tmp_path / "storage"),
        reranker_backend="heuristic",
    )
