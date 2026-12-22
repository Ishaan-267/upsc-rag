"""Schema contract validation tests (single source of truth)."""

import pytest
from pydantic import ValidationError

from app.core.schemas import (
    ChatRequest,
    ChatResponse,
    ChunkPayload,
    Citation,
    HealthResponse,
)


def test_chunk_payload_ncert_defaults():
    chunk = ChunkPayload(
        chunk_id="123e4567-e89b-12d3-a456-426614174000",
        text="Article 356 deals with failure of constitutional machinery in States.",
        source_type="ncert",
        title="Class 11 Polity - Ch 7: Federalism",
        subject="polity",
        gs_paper="GS2",
        class_level=11,
        chapter="Chapter 7: Federalism",
        page_numbers=[168, 169],
    )
    assert chunk.source_type == "ncert"
    assert chunk.publish_date is None
    assert chunk.publish_timestamp is None
    assert chunk.exam_year is None
    assert chunk.page_numbers == [168, 169]


def test_chunk_payload_current_affairs():
    chunk = ChunkPayload(
        chunk_id="123e4567-e89b-12d3-a456-426614174001",
        text="PIB press release on RBI Monetary Policy Committee.",
        source_type="current_affairs",
        title="RBI MPC Keeps Repo Rate Unchanged",
        subject="economy",
        gs_paper="GS3",
        publish_date="2026-08-10",
        publish_timestamp=1786320000,
        source_url="https://pib.gov.in/PressReleasePage.aspx?PRID=12345",
    )
    assert chunk.source_type == "current_affairs"
    assert chunk.class_level is None
    assert chunk.page_numbers == []


def test_chat_request_validation():
    req = ChatRequest(query="Explain Article 356")
    assert req.mode == "auto"
    assert req.subject_filter is None
    assert req.recency_months == 12

    with pytest.raises(ValidationError):
        ChatRequest(query="a")  # too short

    with pytest.raises(ValidationError):
        ChatRequest(query="Explain Article 356", recency_months=0)

    with pytest.raises(ValidationError):
        ChatRequest(query="Explain Article 356", mode="invalid_mode")  # type: ignore[arg-type]


def test_chat_response_and_citation_contract():
    citation = Citation(
        index=1,
        chunk_id="123e4567-e89b-12d3-a456-426614174000",
        source_type="pyq",
        title="UPSC CSE 2023 GS2",
        excerpt="Discuss Article 356 safeguards.",
        gs_paper="GS2",
        exam_year=2023,
        relevance_score=0.88,
    )
    resp = ChatResponse(
        answer="Article 356 safeguards were examined in UPSC Mains [1].",
        query_intent="pyq_practice",
        gs_papers=["GS2"],
        citations=[citation],
        grounded=True,
        latency_ms=42,
        estimated_cost_usd=0.0002,
    )
    assert resp.grounded is True
    assert resp.citations[0].index == 1


def test_health_response_contract():
    health = HealthResponse(
        status="ok",
        qdrant_mode="local",
        collection_name="upsc_corpus",
        indexed_points=0,
    )
    assert health.qdrant_mode == "local"
