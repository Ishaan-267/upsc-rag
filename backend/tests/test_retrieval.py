"""Phase 4 integration tests for Hybrid RRF retrieval, recency filtering, and reranker grounding refusal."""

import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.schemas import ChatResponse
from app.db.qdrant import create_qdrant_client, ensure_collection
from app.main import create_app
from app.services.generator import generate_grounded_response
from app.services.reranker import rerank_chunks
from app.services.retriever import retrieve_chunks
from app.services.router import route_query
from ingestion.indexer import upsert_chunks
from ingestion.seed_sample import build_sample_chunks


@pytest.fixture(scope="module")
def seeded_qdrant_settings(tmp_path_factory) -> Settings:
    """Create an isolated temporary local Qdrant store seeded with the 18 sample UPSC chunks."""
    tmp_dir: Path = tmp_path_factory.mktemp("upsc_qdrant_retrieval")
    cfg = Settings(
        QDRANT_LOCAL_PATH=tmp_dir / "qdrant_data",
        QDRANT_URL=None,
        QDRANT_API_KEY=None,
        QDRANT_COLLECTION="upsc_corpus_retrieval_test",
        USE_MOCK_RAG=False,
        LLM_API_KEY="",  # deterministic local test with zero external API calls
        ENABLE_PHOENIX_TRACING=False,
    )
    client = create_qdrant_client(cfg)
    try:
        ensure_collection(
            client=client,
            collection_name=cfg.QDRANT_COLLECTION,
            dense_size=cfg.DENSE_VECTOR_SIZE,
        )
        upsert_chunks(client, build_sample_chunks(), collection_name=cfg.QDRANT_COLLECTION)
    finally:
        client.close()
    return cfg


def test_hybrid_query_retrieves_ncert_ca_and_pyq(seeded_qdrant_settings: Settings):
    """Gate 4.1: Hybrid query must retrieve NCERT + Current Affairs (plus PYQ when relevant)."""
    client = create_qdrant_client(seeded_qdrant_settings)
    try:
        query = "Explain Article 356 and recent Centre-State developments"
        intent = route_query(query=query, mode="auto", cfg=seeded_qdrant_settings)
        assert intent == "hybrid"

        candidates = retrieve_chunks(
            client=client,
            query=query,
            intent=intent,
            recency_months=12,
            cfg=seeded_qdrant_settings,
            now_utc=datetime(2026, 12, 17, tzinfo=timezone.utc),
        )
        reranked = rerank_chunks(
            query=query,
            candidates=candidates,
            intent=intent,
            cfg=seeded_qdrant_settings,
        )
        source_types = {c.payload.source_type for c in reranked}
        assert "ncert" in source_types
        assert "current_affairs" in source_types
        assert "pyq" in source_types

        response = generate_grounded_response(
            query=query,
            intent=intent,
            reranked_chunks=reranked,
            start_perf_counter=time.perf_counter(),
            cfg=seeded_qdrant_settings,
        )
        assert response.grounded is True
        assert len(response.citations) >= 3
        assert "GS2" in response.gs_papers
        assert "[1]" in response.answer
    finally:
        client.close()


def test_recency_filter_excludes_older_current_affairs(seeded_qdrant_settings: Settings):
    """Gate 4.2: Tightening recency_months filters out older (>12m) archival current affairs chunks."""
    client = create_qdrant_client(seeded_qdrant_settings)
    ref_now = datetime(2026, 12, 17, tzinfo=timezone.utc)
    try:
        query = "Archival Centre-State coordination and Article 356 proclamations"

        wide_window = retrieve_chunks(
            client=client,
            query=query,
            intent="current_affairs",
            recency_months=24,
            cfg=seeded_qdrant_settings,
            now_utc=ref_now,
        )
        tight_window = retrieve_chunks(
            client=client,
            query=query,
            intent="current_affairs",
            recency_months=6,
            cfg=seeded_qdrant_settings,
            now_utc=ref_now,
        )

        wide_dates = {c.payload.publish_date for c in wide_window}
        tight_dates = {c.payload.publish_date for c in tight_window}

        # 2025-05-10 archival PRS brief is ~19 months old relative to 2026-12-17
        assert "2025-05-10" in wide_dates
        assert "2025-05-10" not in tight_dates
        assert "2026-10-18" in tight_dates
    finally:
        client.close()


def test_out_of_scope_query_triggers_reranker_refusal(seeded_qdrant_settings: Settings):
    """Gate 4.3: Out-of-scope query must fail reranker threshold and return grounded=False, citations=[]."""
    app = create_app(seeded_qdrant_settings)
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
