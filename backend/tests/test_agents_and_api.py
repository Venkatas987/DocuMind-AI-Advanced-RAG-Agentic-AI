from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app
from app.retrieval.vector_store import clear_vector_store_cache


def test_end_to_end_upload_query_workflows_and_idk_rule(tmp_settings, monkeypatch):
    monkeypatch.setenv("STORAGE_DIR", tmp_settings.storage_dir)
    monkeypatch.setenv("QDRANT_PATH", tmp_settings.qdrant_path)
    monkeypatch.setenv("QDRANT_MODE", "local")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("LOCAL_EMBEDDINGS_ENABLED", "false")
    monkeypatch.setenv("RERANKER_BACKEND", "heuristic")
    get_settings.cache_clear()

    app = create_app()
    try:
        with TestClient(app) as client:
            # 1. Upload two Markdown documents
            doc_a = b"# Q3 Performance\n\nTotal revenue reached $205.0 million (+34% YoY) with 21.4% operating margin."
            doc_b = b"# Q4 Outlook\n\nProjected Q4 revenue midpoint is $227.0 million (+36.5% YoY) with $48M GPU CapEx."

            r1 = client.post(
                "/api/documents/upload",
                files={"file": ("q3_report.md", doc_a, "text/markdown")},
            )
            assert r1.status_code == 201
            id_a = r1.json()["doc_id"]

            r2 = client.post(
                "/api/documents/upload",
                files={"file": ("q4_outlook.md", doc_b, "text/markdown")},
            )
            assert r2.status_code == 201
            id_b = r2.json()["doc_id"]

            # 2. Verify rendered page image endpoint works
            img_resp = client.get(f"/api/documents/{id_a}/pages/1/image")
            assert img_resp.status_code == 200
            assert img_resp.headers["content-type"] == "image/png"

            # 3. Workflow: QA (auto-routed)
            qa_resp = client.post(
                "/api/query",
                json={"query": "What was total Q3 revenue?", "mode": "auto"},
            )
            assert qa_resp.status_code == 200
            qa_data = qa_resp.json()
            assert qa_data["mode_executed"] == "qa"
            assert len(qa_data["citations"]) >= 1
            assert qa_data["citations"][0]["page_number"] == 1
            assert any(step["node"] == "router" for step in qa_data["agent_trace"])

            # 4. Workflow: Summarize
            sum_resp = client.post(
                "/api/query",
                json={"query": "Summarize both reports", "mode": "summarize"},
            )
            assert sum_resp.status_code == 200
            assert sum_resp.json()["mode_executed"] == "summarize"

            # 5. Workflow: Extract
            ext_resp = client.post(
                "/api/query",
                json={"query": "Extract revenue and CapEx", "mode": "extract"},
            )
            assert ext_resp.status_code == 200
            ext_data = ext_resp.json()
            assert ext_data["mode_executed"] == "extract"
            assert ext_data["structured_data"] is not None

            # 6. Workflow: Compare
            cmp_resp = client.post(
                "/api/query",
                json={
                    "query": "Compare Q3 revenue vs Q4 projected revenue",
                    "mode": "compare",
                    "doc_ids": [id_a, id_b],
                },
            )
            assert cmp_resp.status_code == 200
            cmp_data = cmp_resp.json()
            assert cmp_data["mode_executed"] == "compare"
            assert cmp_data["comparison_matrix"] is not None

            # 7. "I don't know" rule for unrelated query
            idk_resp = client.post(
                "/api/query",
                json={"query": "What is the recipe for chocolate soufflé?", "mode": "qa"},
            )
            assert idk_resp.status_code == 200
            idk_data = idk_resp.json()
            assert "don't know" in idk_data["answer"].lower()
            assert idk_data["citations"] == []
    finally:
        clear_vector_store_cache()
        get_settings.cache_clear()
