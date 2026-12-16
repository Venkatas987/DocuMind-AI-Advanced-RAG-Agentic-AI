from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app


def test_health_endpoint_responds(tmp_settings, monkeypatch):
    monkeypatch.setenv("STORAGE_DIR", tmp_settings.storage_dir)
    monkeypatch.setenv("QDRANT_PATH", tmp_settings.qdrant_path)
    monkeypatch.setenv("QDRANT_MODE", "local")
    get_settings.cache_clear()

    app = create_app()
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["qdrant_mode"] == "local"
    assert data["document_count"] == 0
    assert data["ocr_enabled"] is True

    get_settings.cache_clear()
