"""Grounded UPSC answer generator with strict [n] citations, refusal short-circuit, and cost tracking."""

import logging
import re
import time
from typing import Sequence

from app.core.config import Settings, settings as default_settings
from app.core.schemas import ChatResponse, Citation, GSPaper, QueryIntent
from app.core.tracing import start_span
from app.services.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

# Gemini 3 Flash indicative pricing per 1M tokens (USD) for cost estimation
INPUT_COST_PER_1M_TOKENS_USD = 0.15
OUTPUT_COST_PER_1M_TOKENS_USD = 0.60

REFUSAL_MESSAGE = (
    "I cannot provide a verified answer because the local UPSC corpus does not contain "
    "sufficiently relevant NCERT, official PIB/PRS current affairs, or PYQ sources matching "
    "your query above the grounding confidence threshold. Please refine your UPSC topic, "
    "broaden the subject/recency filters, or ingest the relevant NCERT chapter or PIB feed."
)


def _clean_excerpt(text: str, max_chars: int = 340) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_chars:
        return compact
    clipped = compact[:max_chars].rsplit(" ", 1)[0]
    return f"{clipped}…"


def _build_citations(chunks: Sequence[RetrievedChunk]) -> list[Citation]:
    citations: list[Citation] = []
    for idx, item in enumerate(chunks, start=1):
        p = item.payload
        citations.append(
            Citation(
                index=idx,
                chunk_id=p.chunk_id,
                source_type=p.source_type,
                title=p.title,
                excerpt=_clean_excerpt(p.text),
                gs_paper=p.gs_paper,
                class_level=p.class_level,
                chapter=p.chapter,
                page_numbers=list(p.page_numbers),
                publish_date=p.publish_date,
                exam_year=p.exam_year,
                source_url=p.source_url,
                relevance_score=item.rerank_score,
            )
        )
    return citations


def _collect_gs_papers(citations: Sequence[Citation]) -> list[GSPaper]:
    papers: list[GSPaper] = []
    for c in citations:
        if c.gs_paper and c.gs_paper not in papers:
            papers.append(c.gs_paper)
    return papers


def _format_context_block(chunks: Sequence[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for idx, item in enumerate(chunks, start=1):
        p = item.payload
        meta_parts = [f"type={p.source_type}", f"title={p.title}", f"subject={p.subject}"]
        if p.gs_paper:
            meta_parts.append(f"gs_paper={p.gs_paper}")
        if p.class_level:
            meta_parts.append(f"class={p.class_level}")
        if p.chapter:
            meta_parts.append(f"chapter={p.chapter}")
        if p.page_numbers:
            meta_parts.append(f"pages={p.page_numbers}")
        if p.publish_date:
            meta_parts.append(f"publish_date={p.publish_date}")
        if p.exam_year:
            meta_parts.append(f"exam_year={p.exam_year}")
        header = f"[{idx}] ({' | '.join(meta_parts)})"
        blocks.append(f"{header}\n{p.text}")
    return "\n\n---\n\n".join(blocks)


def _build_system_instruction(intent: QueryIntent, has_pyq: bool) -> str:
    base_rules = (
        "You are a strict, citation-grounded UPSC Civil Services Examination (CSE) mentor.\n"
        "MANDATORY RULES:\n"
        "1. Rely EXCLUSIVELY on the numbered context sources [1]..[N] provided below. "
        "Do NOT introduce any external facts, article numbers, dates, committee names, or figures not present in the sources.\n"
        "2. Place inline numeric citations like [1] or [1][2] immediately after EVERY factual claim, constitutional article, scheme figure, or date. Always write separate brackets like [1][2] rather than grouped commas like [1, 2].\n"
        "3. Never fabricate a citation number that does not exist in the provided sources.\n"
        "4. Write in concise, crisp, exam-ready UPSC academic Markdown.\n"
    )

    if intent == "hybrid":
        pyq_section = (
            "- `### Syllabus & PYQ Link`: Map the topic to GS Paper(s) and highlight the linked UPSC PYQ(s) with citations.\n"
            if has_pyq
            else ""
        )
        return (
            base_rules
            + "\nREQUIRED STRUCTURE (Hybrid Query):\n"
            + "- `### Static NCERT Foundation`: Core constitutional/economic concepts grounded in NCERT sources.\n"
            + "- `### Current Affairs Update`: Recent official PIB/PRS policy developments with dates and citations.\n"
            + pyq_section
        )

    if intent == "pyq_practice":
        return (
            base_rules
            + "\nREQUIRED STRUCTURE (UPSC Mains / PYQ Practice):\n"
            + "- `### Introduction`: 2–3 crisp lines defining the constitutional/economic context with citations.\n"
            + "- `### Key Constitutional & Economic Points`: Bullet points citing articles, committees, mechanisms, and official updates.\n"
            + "- `### Related PYQ & Way Forward`: Reference any linked UPSC PYQ(s) and conclude with an institutional way forward grounded strictly in sources.\n"
        )

    if intent == "current_affairs":
        return (
            base_rules
            + "\nREQUIRED STRUCTURE (Current Affairs):\n"
            + "- `### Official Current Affairs Update`: Summarize key PIB/PRS facts, dates, figures, and UPSC relevance with inline citations.\n"
        )

    return (
        base_rules
        + "\nREQUIRED STRUCTURE (Static NCERT Foundation):\n"
        + "- `### Static NCERT Foundation`: Explain the core concept clearly with exact NCERT citations.\n"
    )


def _extractive_grounded_fallback(
    intent: QueryIntent,
    citations: Sequence[Citation],
    chunks: Sequence[RetrievedChunk],
) -> str:
    """Strictly grounded deterministic synthesis when LLM_API_KEY is not configured locally."""
    ncert_pairs = [(c, ch) for c, ch in zip(citations, chunks, strict=True) if c.source_type == "ncert"]
    ca_pairs = [(c, ch) for c, ch in zip(citations, chunks, strict=True) if c.source_type == "current_affairs"]
    pyq_pairs = [(c, ch) for c, ch in zip(citations, chunks, strict=True) if c.source_type == "pyq"]

    def _sentences(text: str, max_sentences: int = 2) -> str:
        cleaned = re.sub(r"^\[[^\]]+\]\s*", "", text).strip()
        parts = re.split(r"(?<=[.!?])\s+", cleaned)
        return " ".join(parts[:max_sentences]).strip()

    sections: list[str] = []

    if intent == "pyq_practice":
        intro_src = ncert_pairs or ca_pairs or pyq_pairs
        if intro_src:
            c0, ch0 = intro_src[0]
            sections.append(f"### Introduction\n\n{_sentences(ch0.payload.text, 2)} [{c0.index}]")

        bullets: list[str] = []
        for c, ch in ncert_pairs + ca_pairs:
            bullets.append(f"- **{c.title}:** {_sentences(ch.payload.text, 2)} [{c.index}]")
        if bullets:
            sections.append("### Key Constitutional & Economic Points\n\n" + "\n".join(bullets))

        if pyq_pairs:
            pyq_lines = [
                f"- **UPSC {c.exam_year or 'PYQ'} ({c.gs_paper or 'GS'}):** {_sentences(ch.payload.text, 2)} [{c.index}]"
                for c, ch in pyq_pairs
            ]
            sections.append("### Related PYQ & Way Forward\n\n" + "\n".join(pyq_lines))
        return "\n\n".join(sections)

    if ncert_pairs:
        lines = [f"- **{c.title}:** {_sentences(ch.payload.text, 2)} [{c.index}]" for c, ch in ncert_pairs]
        sections.append("### Static NCERT Foundation\n\n" + "\n".join(lines))

    if ca_pairs:
        lines = [
            f"- **{c.title}** ({c.publish_date or 'Official'}): {_sentences(ch.payload.text, 2)} [{c.index}]"
            for c, ch in ca_pairs
        ]
        sections.append("### Current Affairs Update\n\n" + "\n".join(lines))

    if pyq_pairs:
        lines = [
            f"- **{c.title}** ({c.gs_paper or 'GS'}): {_sentences(ch.payload.text, 2)} [{c.index}]"
            for c, ch in pyq_pairs
        ]
        sections.append("### Syllabus & PYQ Link\n\n" + "\n".join(lines))

    return "\n\n".join(sections)


def _estimate_cost_usd(prompt_tokens: int, output_tokens: int) -> float:
    cost = (
        (prompt_tokens / 1_000_000.0) * INPUT_COST_PER_1M_TOKENS_USD
        + (output_tokens / 1_000_000.0) * OUTPUT_COST_PER_1M_TOKENS_USD
    )
    return round(cost, 6)


def generate_grounded_response(
    query: str,
    intent: QueryIntent,
    reranked_chunks: Sequence[RetrievedChunk],
    start_perf_counter: float,
    cfg: Settings = default_settings,
) -> ChatResponse:
    """Generate a strictly grounded UPSC response or short-circuit with grounded=False."""
    with start_span("generator.generate_grounded_response"):
        # Non-negotiable Rule 7: Zero Silent Hallucinations
        if not reranked_chunks:
            elapsed_ms = max(1, int((time.perf_counter() - start_perf_counter) * 1000))
            return ChatResponse(
                answer=REFUSAL_MESSAGE,
                query_intent=intent,
                gs_papers=[],
                citations=[],
                grounded=False,
                latency_ms=elapsed_ms,
                estimated_cost_usd=0.0,
            )

        citations = _build_citations(reranked_chunks)
        gs_papers = _collect_gs_papers(citations)
        has_pyq = any(c.source_type == "pyq" for c in citations)

        answer_text = ""
        estimated_cost = 0.0

        if cfg.LLM_API_KEY:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=cfg.LLM_API_KEY,
                http_options=types.HttpOptions(timeout=35_000),
            )
            system_instruction = _build_system_instruction(intent, has_pyq=has_pyq)
            context_block = _format_context_block(reranked_chunks)
            user_prompt = (
                f"USER QUESTION:\n{query}\n\n"
                f"VERIFIED NUMBERED SOURCES:\n{context_block}\n\n"
                "Answer strictly using only the verified sources above with inline [n] citations."
            )

            candidate_models = [cfg.LLM_MODEL]
            for fallback_model in ("gemini-3.5-flash-lite", "gemini-3.5-flash"):
                if fallback_model not in candidate_models:
                    candidate_models.append(fallback_model)

            for model_id in candidate_models:
                try:
                    response = client.models.generate_content(
                        model=model_id,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.15,
                            max_output_tokens=1024,
                        ),
                    )
                    answer_text = (response.text or "").strip()
                    usage = getattr(response, "usage_metadata", None)
                    if usage is not None:
                        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                        estimated_cost = _estimate_cost_usd(in_tok, out_tok)
                    if answer_text:
                        break
                except Exception as exc:
                    logger.warning(
                        "Gemini generation failed on %s (%s); trying fallback.",
                        model_id,
                        exc,
                    )

        if not answer_text:
            answer_text = _extractive_grounded_fallback(intent, citations, reranked_chunks)

        elapsed_ms = max(1, int((time.perf_counter() - start_perf_counter) * 1000))
        return ChatResponse(
            answer=answer_text,
            query_intent=intent,
            gs_papers=gs_papers,
            citations=citations,
            grounded=True,
            latency_ms=elapsed_ms,
            estimated_cost_usd=estimated_cost,
        )
