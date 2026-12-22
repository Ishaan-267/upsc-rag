"""Chat endpoint for grounded UPSC RAG queries (supports USE_MOCK_RAG mode)."""

import time
from fastapi import APIRouter, HTTPException, Request

from app.core.config import Settings
from app.core.schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    GSPaper,
    QueryIntent,
)
from app.db.qdrant import make_chunk_id
from app.services.generator import generate_grounded_response
from app.services.reranker import rerank_chunks
from app.services.retriever import retrieve_chunks
from app.services.router import route_query

router = APIRouter(prefix="/api/v1", tags=["chat"])

_OUT_OF_SCOPE_HINTS = ("tiramisu", "recipe", "pasta", "cricket score", "horoscope", "movie review")


def _build_mock_response(payload: ChatRequest) -> ChatResponse:
    """Deterministic schema-valid mock response for UI/API testing with zero external API calls."""
    t0 = time.perf_counter()
    query_lower = payload.query.lower()

    if any(term in query_lower for term in _OUT_OF_SCOPE_HINTS):
        elapsed = max(1, int((time.perf_counter() - t0) * 1000))
        return ChatResponse(
            answer=(
                "I cannot answer this question from the verified UPSC study corpus. "
                "No retrieved NCERT, PIB/PRS current affairs, or PYQ sources met the "
                "relevance threshold for grounding."
            ),
            query_intent="static",
            gs_papers=[],
            citations=[],
            grounded=False,
            latency_ms=elapsed,
            estimated_cost_usd=0.0,
        )

    mode_to_intent: dict[str, QueryIntent] = {
        "auto": "hybrid",
        "ncert_only": "static",
        "current_affairs_only": "current_affairs",
        "pyq_practice": "pyq_practice",
    }
    intent: QueryIntent = mode_to_intent[payload.mode]

    ncert_citation = Citation(
        index=1,
        chunk_id=make_chunk_id("mock_ncert_polity", "article_356_federalism"),
        source_type="ncert",
        title="Class 11 Polity - Ch 7: Federalism",
        excerpt=(
            "Article 356 empowers the President to proclaim President's Rule in a State "
            "if satisfied that the government of the State cannot be carried on in accordance "
            "with the provisions of the Constitution. The Sarkaria Commission (1983) recommended "
            "that Article 356 should be used sparingly, only as a measure of last resort."
        ),
        gs_paper="GS2",
        class_level=11,
        chapter="Chapter 7: Federalism",
        page_numbers=[168, 169],
        publish_date=None,
        exam_year=None,
        source_url=None,
        relevance_score=0.91,
    )

    ca_citation = Citation(
        index=2,
        chunk_id=make_chunk_id("mock_pib_polity", "inter_state_council_2026"),
        source_type="current_affairs",
        title="PIB: Inter-State Council Standing Committee Reviews Cooperative Federalism Reforms",
        excerpt=(
            "The Standing Committee of the Inter-State Council reviewed recommendations on "
            "Centre-State fiscal transfers, Governor-State coordination, and timely parliamentary "
            "scrutiny of proclamations under Article 356 in line with S.R. Bommai safeguards."
        ),
        gs_paper="GS2",
        class_level=None,
        chapter=None,
        page_numbers=[],
        publish_date="2026-08-14",
        exam_year=None,
        source_url="https://pib.gov.in/PressReleasePage.aspx?PRID=mock-20260814",
        relevance_score=0.86,
    )

    pyq_citation = Citation(
        index=3,
        chunk_id=make_chunk_id("mock_pyq_gs2", "2023_cooperative_federalism"),
        source_type="pyq",
        title="UPSC CSE Mains 2023 (GS2): Centre-State Relations & Article 356",
        excerpt=(
            "Discuss the constitutional safeguards against the misuse of Article 356 in India "
            "in light of the S.R. Bommai judgment and recommendations of the Sarkaria and "
            "Punchhi Commissions. (150 words, 10 marks)"
        ),
        gs_paper="GS2",
        class_level=None,
        chapter=None,
        page_numbers=[],
        publish_date=None,
        exam_year=2023,
        source_url=None,
        relevance_score=0.82,
    )

    if intent == "static":
        citations = [ncert_citation]
        answer = (
            "### Static NCERT Foundation\n\n"
            "Under **Article 356** of the Constitution, the President may proclaim President's Rule "
            "when a State's constitutional machinery breaks down [1]. The **Sarkaria Commission (1983)** "
            "emphasized that this emergency power must be invoked sparingly and only as a measure of "
            "last resort [1]."
        )
    elif intent == "current_affairs":
        ca_only = ca_citation.model_copy(update={"index": 1})
        citations = [ca_only]
        answer = (
            "### Official Current Affairs Update\n\n"
            "Recent deliberations by the **Inter-State Council Standing Committee** focused on "
            "strengthening cooperative federalism, improving Governor-State coordination, and "
            "reinforcing S.R. Bommai constitutional safeguards on Article 356 proclamations [1]."
        )
    elif intent == "pyq_practice":
        c1 = ncert_citation.model_copy(update={"index": 1})
        c2 = pyq_citation.model_copy(update={"index": 2})
        citations = [c1, c2]
        answer = (
            "### UPSC Mains Answer Framework\n\n"
            "**Introduction:** Article 356 provides for President's Rule upon failure of constitutional "
            "machinery in a State, balancing national unity with federal autonomy [1].\n\n"
            "**Key Constitutional & Institutional Safeguards:**\n"
            "- **Sarkaria Commission (1983):** Recommended invoking Article 356 strictly as a last resort [1].\n"
            "- **Judicial & Commission Benchmarks:** The S.R. Bommai judgment and Punchhi Commission "
            "reinforce floor-test mandates and judicial review, directly tested in UPSC Mains [2].\n\n"
            "**Way Forward:** Institutionalize Inter-State Council consultations to preserve cooperative federalism [1][2]."
        )
    else:
        citations = [ncert_citation, ca_citation, pyq_citation]
        answer = (
            "### Static NCERT Foundation\n\n"
            "**Article 356** authorizes President's Rule when a State government cannot function in "
            "accordance with constitutional provisions, though the **Sarkaria Commission (1983)** "
            "advised using it only as a last resort [1].\n\n"
            "### Current Affairs Update\n\n"
            "In recent official proceedings, the **Inter-State Council Standing Committee** reviewed "
            "measures to deepen cooperative federalism, streamline Centre-State coordination, and "
            "uphold S.R. Bommai safeguards on Article 356 [2].\n\n"
            "### Syllabus & PYQ Link\n\n"
            "This topic maps directly to **GS Paper 2 (Polity & Governance)** and was examined in "
            "**UPSC CSE Mains 2023** on constitutional safeguards against misuse of Article 356 [3]."
        )

    gs_papers: list[GSPaper] = []
    for c in citations:
        if c.gs_paper and c.gs_paper not in gs_papers:
            gs_papers.append(c.gs_paper)

    elapsed = max(1, int((time.perf_counter() - t0) * 1000))
    return ChatResponse(
        answer=answer,
        query_intent=intent,
        gs_papers=gs_papers,
        citations=citations,
        grounded=True,
        latency_ms=elapsed,
        estimated_cost_usd=0.0,
    )


@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest, request: Request) -> ChatResponse:
    cfg: Settings = request.app.state.settings
    if cfg.USE_MOCK_RAG:
        return _build_mock_response(payload)

    client = getattr(request.app.state, "qdrant_client", None)
    if client is None:
        raise HTTPException(status_code=503, detail="Qdrant storage client is not initialized.")

    t0 = time.perf_counter()
    intent = route_query(query=payload.query, mode=payload.mode, cfg=cfg)
    candidates = retrieve_chunks(
        client=client,
        query=payload.query,
        intent=intent,
        subject_filter=payload.subject_filter,
        recency_months=payload.recency_months,
        cfg=cfg,
    )
    reranked = rerank_chunks(
        query=payload.query,
        candidates=candidates,
        intent=intent,
        cfg=cfg,
    )
    return generate_grounded_response(
        query=payload.query,
        intent=intent,
        reranked_chunks=reranked,
        start_perf_counter=t0,
        cfg=cfg,
    )
