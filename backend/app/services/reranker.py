"""FastEmbed cross-encoder reranker with sigmoid calibration, threshold cutoff, and hybrid balancing."""

import logging
import math
from functools import lru_cache
from typing import Sequence

from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.core.config import Settings, settings as default_settings
from app.core.schemas import QueryIntent
from app.core.tracing import start_span
from app.services.retriever import RetrievedChunk

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_reranker_model(model_name: str = default_settings.RERANKER_MODEL_NAME) -> TextCrossEncoder:
    logger.info("Loading FastEmbed cross-encoder reranker: %s", model_name)
    return TextCrossEncoder(model_name=model_name)


def _calibrated_sigmoid(logit: float, bias: float = 3.0, temperature: float = 1.5) -> float:
    """Calibrated sigmoid mapping MS-MARCO MiniLM cross-encoder logits into [0.0, 1.0].

    MS-MARCO MiniLM-L-6-v2 outputs raw logits where out-of-domain negatives cluster around
    [-11.5, -7.0] while relevant multi-clause passages score [-2.5, +8.5]. Shifting by +3.0
    and scaling by 1.5 aligns the 0.25 grounding threshold cleanly between partial-match UPSC
    passages and unrelated/out-of-scope passages.
    """
    scaled = (logit + bias) / temperature
    if scaled >= 0:
        z = math.exp(-scaled)
        return 1.0 / (1.0 + z)
    z = math.exp(scaled)
    return z / (1.0 + z)


def rerank_chunks(
    query: str,
    candidates: Sequence[RetrievedChunk],
    intent: QueryIntent,
    cfg: Settings = default_settings,
) -> list[RetrievedChunk]:
    """Score (query, title + chunk.text) pairs, drop below threshold, and apply balanced retention."""
    with start_span("reranker.rerank_chunks"):
        if not candidates:
            return []

        model = get_reranker_model(cfg.RERANKER_MODEL_NAME)
        docs = [f"{c.payload.title}\n{c.payload.text}" for c in candidates]
        raw_logits = list(model.rerank(query=query, documents=docs))

        scored: list[RetrievedChunk] = []
        for candidate, raw_logit in zip(candidates, raw_logits, strict=True):
            prob = _calibrated_sigmoid(float(raw_logit))
            if prob >= cfg.RERANKER_THRESHOLD:
                scored.append(
                    RetrievedChunk(
                        payload=candidate.payload,
                        retrieval_score=candidate.retrieval_score,
                        rerank_score=round(prob, 4),
                    )
                )

        if not scored:
            return []

        scored.sort(key=lambda item: item.rerank_score, reverse=True)
        final_k = cfg.FINAL_TOP_K

        if intent == "hybrid":
            return _select_balanced_hybrid(scored, final_k=final_k)

        if intent == "pyq_practice":
            return _select_balanced_pyq(scored, final_k=final_k)

        return scored[:final_k]


def _select_balanced_hybrid(
    scored: list[RetrievedChunk],
    final_k: int,
) -> list[RetrievedChunk]:
    """Ensure >=2 NCERT + >=2 Current Affairs (when above threshold) + up to 1 PYQ, up to final_k."""
    selected: list[RetrievedChunk] = []
    selected_ids: set[str] = set()

    def _take(source_type: str, count: int) -> None:
        taken = 0
        for item in scored:
            if len(selected) >= final_k or taken >= count:
                break
            cid = item.payload.chunk_id
            if item.payload.source_type == source_type and cid not in selected_ids:
                selected.append(item)
                selected_ids.add(cid)
                taken += 1

    # Guaranteed balanced foundation + recency + syllabus PYQ link
    _take("ncert", 2)
    _take("current_affairs", 2)
    _take("pyq", 1)

    # Fill remaining slots by highest reranker score
    for item in scored:
        if len(selected) >= final_k:
            break
        cid = item.payload.chunk_id
        if cid not in selected_ids:
            selected.append(item)
            selected_ids.add(cid)

    # Keep deterministic high-score ordering within the selected balanced set
    selected.sort(key=lambda x: x.rerank_score, reverse=True)
    return selected


def _select_balanced_pyq(
    scored: list[RetrievedChunk],
    final_k: int,
) -> list[RetrievedChunk]:
    """Ensure PYQ practice answers always retain relevant PYQs alongside NCERT foundations."""
    selected: list[RetrievedChunk] = []
    selected_ids: set[str] = set()

    def _take(source_type: str, count: int) -> None:
        taken = 0
        for item in scored:
            if len(selected) >= final_k or taken >= count:
                break
            cid = item.payload.chunk_id
            if item.payload.source_type == source_type and cid not in selected_ids:
                selected.append(item)
                selected_ids.add(cid)
                taken += 1

    _take("pyq", 2)
    _take("ncert", 2)
    _take("current_affairs", 1)

    for item in scored:
        if len(selected) >= final_k:
            break
        cid = item.payload.chunk_id
        if cid not in selected_ids:
            selected.append(item)
            selected_ids.add(cid)

    selected.sort(key=lambda x: x.rerank_score, reverse=True)
    return selected
