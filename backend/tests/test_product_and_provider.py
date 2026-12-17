"""Tests for Task 9/10: caching, background ingestion, SSE streaming, metadata filters, and swappable LLM provider."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.agents.graph import build_documind_graph
from app.config import Settings
from app.llm import LLMService
from app.main import app
from app.models.schemas import DocumentChunk
from app.retrieval.vector_store import clear_vector_store_cache, get_vector_store
from app.storage.manifest import DocumentStore


class _FakeSecondProviderLLM(LLMService):
    """Proves model provider can be swapped cleanly through LLMService."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.model_name = "fake-local-llama-3.1"

    @property
    def is_configured(self) -> bool:
        return True

    def chat_completion(self, messages, temperature: float = 0.1, max_tokens: int = 1400) -> str:
        return "Second provider response grounded in [1]."

    def chat_json(self, messages, temperature: float = 0.0, max_tokens: int = 1800) -> dict:
        return {"route": "qa", "reason": "fake second provider"}


def test_fake_second_provider_swappable(tmp_path: Path) -> None:
    clear_vector_store_cache()
    settings = Settings(
        qdrant_mode="local",
        qdrant_path=str(tmp_path / "qdrant"),
        storage_dir=str(tmp_path / "storage"),
        local_embeddings_enabled=False,
        reranker_backend="heuristic",
    )
    store = DocumentStore(tmp_path / "storage")
    vs = get_vector_store(settings)
    vs.upsert_chunks(
        [
            DocumentChunk(
                chunk_id="doc1_p2_c0",
                doc_id="doc1",
                doc_name="spec.txt",
                page_number=2,
                chunk_index=0,
                element_type="text",
                section="Limits",
                content="Rate limit is 40 requests per minute for query endpoints.",
                token_estimate=10,
            )
        ]
    )

    graph = build_documind_graph(settings, store, vs, _FakeSecondProviderLLM(settings))
    out = graph.invoke(
        {"query": "What is the rate limit for query endpoints?", "mode_requested": "qa", "trace": [], "warnings": []},
        config={"configurable": {"thread_id": "t_swap"}},
    )
    assert "Second provider response" in out["answer"]
    assert len(out["citations"]) == 1
    assert out["citations"][0].page_number == 2
    clear_vector_store_cache()


def test_metadata_filters_page_range_and_file_type(tmp_path: Path) -> None:
    clear_vector_store_cache()
    settings = Settings(
        qdrant_mode="local",
        qdrant_path=str(tmp_path / "qdrant"),
        storage_dir=str(tmp_path / "storage"),
        local_embeddings_enabled=False,
    )
    vs = get_vector_store(settings)
    vs.upsert_chunks(
        [
            DocumentChunk(
                chunk_id="d1_p1",
                doc_id="d1",
                doc_name="alpha.pdf",
                page_number=1,
                chunk_index=0,
                element_type="text",
                content="Qdrant hybrid search supports vector filtering.",
            ),
            DocumentChunk(
                chunk_id="d2_p5",
                doc_id="d2",
                doc_name="beta.txt",
                page_number=5,
                chunk_index=0,
                element_type="text",
                content="Qdrant hybrid search supports page range filtering.",
            ),
        ]
    )

    hits_txt = vs.hybrid_search("Qdrant filtering", file_types=["txt"], top_k=5)
    assert len(hits_txt) == 1
    assert hits_txt[0].chunk.doc_name == "beta.txt"

    hits_p1 = vs.hybrid_search("Qdrant filtering", page_min=1, page_max=2, top_k=5)
    assert len(hits_p1) == 1
    assert hits_p1[0].chunk.page_number == 1
    clear_vector_store_cache()


def test_async_upload_stream_and_answer_cache(tmp_path: Path, monkeypatch) -> None:
    clear_vector_store_cache()
    monkeypatch.setenv("QDRANT_MODE", "local")
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("LOCAL_EMBEDDINGS_ENABLED", "false")
    monkeypatch.setenv("RERANKER_BACKEND", "heuristic")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    from app.config import get_settings

    get_settings.cache_clear()
    client = TestClient(app)

    resp = client.post(
        "/api/documents/upload-async",
        files={"file": ("notes.txt", b"DocuMind AI supports SSE streaming and Qdrant filtering.", "text/plain")},
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    job_status = None
    for _ in range(30):
        poll = client.get(f"/api/documents/jobs/{job_id}")
        assert poll.status_code == 200
        job_status = poll.json()
        if job_status["status"] in {"ready", "failed"}:
            break
        time.sleep(0.1)
    assert job_status is not None
    assert job_status["status"] == "ready"

    # Stream endpoint
    stream_resp = client.post(
        "/api/query/stream",
        json={"query": "What does DocuMind AI support?", "mode": "qa"},
    )
    assert stream_resp.status_code == 200
    assert "event: trace" in stream_resp.text
    assert "event: token" in stream_resp.text
    assert "event: done" in stream_resp.text

    # Second identical query hits answer cache
    cached_resp = client.post(
        "/api/query",
        json={"query": "What does DocuMind AI support?", "mode": "qa"},
    )
    assert cached_resp.status_code == 200
    data = json.loads(cached_resp.text)
    assert data["retrieval_stats"].get("cache_hit") is True
    get_settings.cache_clear()
    clear_vector_store_cache()


def test_daily_gemini_cap_returns_polite_message(tmp_path: Path, monkeypatch) -> None:
    from app.config import get_settings
    from app.llm import DailyQuotaExceededError, check_and_increment_daily_cap, reset_daily_cap_for_tests

    clear_vector_store_cache()
    reset_daily_cap_for_tests()
    monkeypatch.setenv("QDRANT_MODE", "local")
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("LOCAL_EMBEDDINGS_ENABLED", "false")
    monkeypatch.setenv("RERANKER_BACKEND", "heuristic")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setenv("GEMINI_DAILY_CAP", "2")
    get_settings.cache_clear()

    # Cap allows 2 calls, 3rd raises DailyQuotaExceededError
    check_and_increment_daily_cap(2)
    check_and_increment_daily_cap(2)
    try:
        check_and_increment_daily_cap(2)
        raise AssertionError("Expected DailyQuotaExceededError")
    except DailyQuotaExceededError as exc:
        assert "Demo limit reached for today, please try again tomorrow." in str(exc)

    # Seed 1 chunk so qa_synthesis_node calls LLMService (which hits the daily cap)
    from app.config import get_settings as _gs

    vs = get_vector_store(_gs())
    vs.upsert_chunks(
        [
            DocumentChunk(
                chunk_id="cap_p1",
                doc_id="cap_doc",
                doc_name="policy.txt",
                page_number=1,
                chunk_index=0,
                element_type="text",
                content="Policy rule: AES-256 encryption is mandatory for all documents.",
            )
        ]
    )

    # Also verify /api/query surfaces HTTP 429 with that exact message
    client = TestClient(app)
    resp = client.post(
        "/api/query",
        json={"query": "What encryption is mandatory for documents?", "mode": "qa"},
    )
    assert resp.status_code == 429
    assert resp.json()["detail"] == "Demo limit reached for today, please try again tomorrow."

    reset_daily_cap_for_tests()
    get_settings.cache_clear()
    clear_vector_store_cache()


def test_preindexed_storage_seeds_without_docling(tmp_path: Path, monkeypatch) -> None:
    import app.ingestion.pipeline as pipeline_mod
    from app.config import get_settings

    preindexed = Path(__file__).resolve().parents[2] / "deploy" / "huggingface" / "preindexed_data" / "storage"
    if not preindexed.exists():
        return

    clear_vector_store_cache()
    monkeypatch.setenv("QDRANT_MODE", "local")
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("LOCAL_EMBEDDINGS_ENABLED", "false")
    monkeypatch.setenv("RERANKER_BACKEND", "heuristic")
    monkeypatch.setenv("AUTO_SEED_SAMPLE_DOCS", "true")
    monkeypatch.setenv("PREINDEXED_STORAGE_DIR", str(preindexed))
    get_settings.cache_clear()

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("Docling / ingest_document must not be called when preindexed storage is present")

    monkeypatch.setattr(pipeline_mod, "ingest_document_file", _fail_if_called)

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["document_count"] == 4
        assert health["collection_points"] > 0

    get_settings.cache_clear()
    clear_vector_store_cache()
