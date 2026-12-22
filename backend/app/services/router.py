"""Query intent router: maps user mode/query into static | current_affairs | hybrid | pyq_practice."""

import json
import logging
from typing import Optional

from app.core.config import Settings, settings as default_settings
from app.core.schemas import QueryIntent, QueryMode
from app.core.tracing import start_span

logger = logging.getLogger(__name__)

_MODE_TO_INTENT: dict[QueryMode, Optional[QueryIntent]] = {
    "auto": None,
    "ncert_only": "static",
    "current_affairs_only": "current_affairs",
    "pyq_practice": "pyq_practice",
}

_PYQ_CUES = (
    "pyq",
    "previous year",
    "mains",
    "mains-ready",
    "prelims question",
    "answer structure",
    "150 words",
    "250 words",
    "critically examine",
    "critically analyze",
    "way forward",
)

_CURRENT_AFFAIRS_CUES = (
    "recent",
    "latest",
    "current affairs",
    "current",
    "pib",
    "prs",
    "2025",
    "2026",
    "update",
    "updates",
    "developments",
    "16th finance",
    "this year",
    "recently",
    "new bill",
    "mpc",
    "cross-border",
    "16 billion",
)

_STATIC_CUES = (
    "ncert",
    "define",
    "what is",
    "explain article",
    "article 356",
    "article 280",
    "article 263",
    "article 32",
    "article 368",
    "basic structure",
    "fundamental rights",
    "seventh schedule",
    "fiscal deficit",
    "revenue deficit",
    "primary deficit",
    "repo rate",
    "frbm",
    "sarkaria",
    "cooperative federalism",
)


def heuristic_route_query(query: str) -> QueryIntent:
    """Deterministic UPSC query intent classifier (zero external API dependency)."""
    q = query.lower().strip()

    has_pyq = any(cue in q for cue in _PYQ_CUES)
    has_ca = any(cue in q for cue in _CURRENT_AFFAIRS_CUES)
    has_static = any(cue in q for cue in _STATIC_CUES)

    if has_pyq:
        return "pyq_practice"
    if has_ca and has_static:
        return "hybrid"
    if has_ca and not has_static:
        if any(w in q for w in ("explain", "compare", "link", "relate", "impact", "significance")):
            return "hybrid"
        return "current_affairs"
    if has_static:
        return "static"
    # Default auto behavior for broad UPSC analytical queries: hybrid ensures static+CA linkage
    return "hybrid"


def _llm_route_query(query: str, cfg: Settings) -> Optional[QueryIntent]:
    """Fast structured Gemini classification when LLM_API_KEY is configured."""
    if not cfg.LLM_API_KEY or cfg.USE_MOCK_RAG:
        return None

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=cfg.LLM_API_KEY,
            http_options=types.HttpOptions(timeout=12_000),
        )
        prompt = (
            "Classify this UPSC aspirant query into exactly one intent:\n"
            '- "static": pure textbook/constitutional/economic concept (NCERT foundation only)\n'
            '- "current_affairs": exclusively asks for recent PIB/PRS news, updates, or latest policy decisions\n'
            '- "hybrid": connects static NCERT/constitutional foundations with recent developments, schemes, or policy updates\n'
            '- "pyq_practice": asks for UPSC Mains/Prelims answer structure, practice, or previous year questions\n\n'
            f"Query: {query}\n"
            'Respond strictly as JSON: {"intent": "<static|current_affairs|hybrid|pyq_practice>"}'
        )
        router_model = cfg.LLM_MODEL
        response = client.models.generate_content(
            model=router_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=40,
                response_mime_type="application/json",
            ),
        )
        raw = (response.text or "").strip()
        data = json.loads(raw)
        intent = data.get("intent")
        if intent in ("static", "current_affairs", "hybrid", "pyq_practice"):
            return intent
    except Exception as exc:
        logger.warning("LLM router fallback triggered (%s); using heuristic router.", exc)
    return None


def route_query(
    query: str,
    mode: QueryMode = "auto",
    cfg: Settings = default_settings,
) -> QueryIntent:
    """Resolve final QueryIntent respecting explicit user mode first, then LLM/heuristic routing."""
    with start_span("router.route_query"):
        explicit = _MODE_TO_INTENT[mode]
        if explicit is not None:
            return explicit

        llm_intent = _llm_route_query(query, cfg)
        if llm_intent is not None:
            return llm_intent

        return heuristic_route_query(query)
