"""FastAPI endpoint tests with isolated temporary Qdrant Local On-Disk directory."""

from pathlib import Path
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.schemas import ChatResponse, HealthResponse
from app.main import create_app


def _make_test_settings(tmp_path: Path) -> Settings:
    return Settings(
        QDRANT_LOCAL_PATH=tmp_path / "qdrant_test_data",
        QDRANT_URL=None,
        QDRANT_API_KEY=None,
        QDRANT_COLLECTION="upsc_corpus_test",
        USE_MOCK_RAG=True,
        ENABLE_PHOENIX_TRACING=False,
    )


def test_health_endpoint_local_mode(tmp_path: Path):
    cfg = _make_test_settings(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        body = HealthResponse.model_validate(resp.json())
        assert body.status == "ok"
        assert body.qdrant_mode == "local"
        assert body.collection_name == "upsc_corpus_test"
        assert body.indexed_points == 0


def test_chat_endpoint_mock_hybrid(tmp_path: Path):
    cfg = _make_test_settings(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={
                "query": "Explain Article 356 and recent Centre-State developments",
                "mode": "auto",
                "subject_filter": "polity",
                "recency_months": 12,
            },
        )
        assert resp.status_code == 200
        data = ChatResponse.model_validate(resp.json())
        assert data.grounded is True
        assert data.query_intent == "hybrid"
        assert len(data.citations) == 3
        source_types = {c.source_type for c in data.citations}
        assert source_types == {"ncert", "current_affairs", "pyq"}
        assert "[1]" in data.answer and "[2]" in data.answer and "[3]" in data.answer


def test_chat_endpoint_mock_refusal_out_of_scope(tmp_path: Path):
    cfg = _make_test_settings(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={"query": "What is the recipe for tiramisu?"},
        )
        assert resp.status_code == 200
        data = ChatResponse.model_validate(resp.json())
        assert data.grounded is False
        assert data.citations == []
        assert data.estimated_cost_usd == 0.0
