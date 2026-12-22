"""Hybrid Dense + BM25 RRF retriever with UPSC split-retrieval and recency metadata filtering."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

from qdrant_client import QdrantClient, models

from app.core.config import Settings, settings as default_settings
from app.core.schemas import ChunkPayload, QueryIntent, SourceType, SubjectType
from app.core.tracing import start_span
from app.services.embeddings import embed_query

RetrievalStrategy = Literal["dense", "hybrid_rrf"]


@dataclass
class RetrievedChunk:
    payload: ChunkPayload
    retrieval_score: float
    rerank_score: float = 0.0


def compute_recency_cutoff_epoch(
    recency_months: Optional[int],
    now_utc: Optional[datetime] = None,
) -> Optional[int]:
    """Compute UTC epoch lower bound for Qdrant Range filtering on publish_timestamp."""
    if recency_months is None:
        return None
    ref_time = now_utc or datetime.now(tz=timezone.utc)
    cutoff = ref_time - timedelta(days=int(recency_months) * 30)
    return int(cutoff.timestamp())


def build_qdrant_filter(
    source_type: Optional[SourceType] = None,
    subject_filter: Optional[SubjectType] = None,
    recency_months: Optional[int] = None,
    now_utc: Optional[datetime] = None,
) -> Optional[models.Filter]:
    """Build Qdrant metadata Filter for source_type, subject, and CA recency window."""
    must: list[models.Condition] = []

    if source_type is not None:
        must.append(
            models.FieldCondition(
                key="source_type",
                match=models.MatchValue(value=source_type),
            )
        )

    if subject_filter is not None:
        must.append(
            models.FieldCondition(
                key="subject",
                match=models.MatchValue(value=subject_filter),
            )
        )

    if source_type == "current_affairs" and recency_months is not None:
        cutoff_epoch = compute_recency_cutoff_epoch(recency_months, now_utc=now_utc)
        if cutoff_epoch is not None:
            must.append(
                models.FieldCondition(
                    key="publish_timestamp",
                    range=models.Range(gte=cutoff_epoch),
                )
            )

    return models.Filter(must=must) if must else None


def _run_branch_query(
    client: QdrantClient,
    collection_name: str,
    dense_vec: list[float],
    sparse_vec: models.SparseVector,
    query_filter: Optional[models.Filter],
    limit: int,
    strategy: RetrievalStrategy = "hybrid_rrf",
) -> list[RetrievedChunk]:
    """Execute a single Qdrant query_points call using either Dense-Only or Hybrid RRF."""
    if strategy == "dense":
        response = client.query_points(
            collection_name=collection_name,
            query=dense_vec,
            using="dense",
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
    else:
        prefetch_limit = max(limit * 2, 15)
        response = client.query_points(
            collection_name=collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using="dense",
                    filter=query_filter,
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=sparse_vec,
                    using="bm25",
                    filter=query_filter,
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

    results: list[RetrievedChunk] = []
    for pt in response.points:
        if not pt.payload:
            continue
        payload = ChunkPayload.model_validate(pt.payload)
        results.append(
            RetrievedChunk(
                payload=payload,
                retrieval_score=float(pt.score or 0.0),
            )
        )
    return results


def _merge_dedup(branches: list[list[RetrievedChunk]]) -> list[RetrievedChunk]:
    """Merge branch outputs and deduplicate by chunk_id, keeping highest retrieval score."""
    seen: dict[str, RetrievedChunk] = {}
    for branch in branches:
        for item in branch:
            cid = item.payload.chunk_id
            if cid not in seen or item.retrieval_score > seen[cid].retrieval_score:
                seen[cid] = item
    return sorted(seen.values(), key=lambda x: x.retrieval_score, reverse=True)


def retrieve_chunks(
    client: QdrantClient,
    query: str,
    intent: QueryIntent,
    subject_filter: Optional[SubjectType] = None,
    recency_months: Optional[int] = 12,
    cfg: Settings = default_settings,
    strategy: RetrievalStrategy = "hybrid_rrf",
    now_utc: Optional[datetime] = None,
) -> list[RetrievedChunk]:
    """Retrieve UPSC corpus chunks with split static/CA/PYQ branches to prevent recency crowding."""
    with start_span("retriever.retrieve_chunks"):
        dense_vec, sparse_vec = embed_query(query)
        collection = cfg.QDRANT_COLLECTION
        top_k = cfg.TOP_K_PER_BRANCH

        if intent == "static":
            flt = build_qdrant_filter(
                source_type="ncert",
                subject_filter=subject_filter,
            )
            return _run_branch_query(
                client, collection, dense_vec, sparse_vec, flt, limit=top_k, strategy=strategy
            )

        if intent == "current_affairs":
            flt = build_qdrant_filter(
                source_type="current_affairs",
                subject_filter=subject_filter,
                recency_months=recency_months,
                now_utc=now_utc,
            )
            return _run_branch_query(
                client, collection, dense_vec, sparse_vec, flt, limit=top_k, strategy=strategy
            )

        if intent == "pyq_practice":
            pyq_branch = _run_branch_query(
                client,
                collection,
                dense_vec,
                sparse_vec,
                build_qdrant_filter(source_type="pyq", subject_filter=subject_filter),
                limit=max(4, min(top_k, 5)),
                strategy=strategy,
            )
            ncert_branch = _run_branch_query(
                client,
                collection,
                dense_vec,
                sparse_vec,
                build_qdrant_filter(source_type="ncert", subject_filter=subject_filter),
                limit=top_k,
                strategy=strategy,
            )
            ca_branch = _run_branch_query(
                client,
                collection,
                dense_vec,
                sparse_vec,
                build_qdrant_filter(
                    source_type="current_affairs",
                    subject_filter=subject_filter,
                    recency_months=recency_months,
                    now_utc=now_utc,
                ),
                limit=4,
                strategy=strategy,
            )
            return _merge_dedup([pyq_branch, ncert_branch, ca_branch])

        # Hybrid UPSC Split-Retrieval Rule:
        # Separate filtered hybrid searches for NCERT, Current Affairs (with recency), and PYQ
        ncert_branch = _run_branch_query(
            client,
            collection,
            dense_vec,
            sparse_vec,
            build_qdrant_filter(source_type="ncert", subject_filter=subject_filter),
            limit=top_k,
            strategy=strategy,
        )
        ca_branch = _run_branch_query(
            client,
            collection,
            dense_vec,
            sparse_vec,
            build_qdrant_filter(
                source_type="current_affairs",
                subject_filter=subject_filter,
                recency_months=recency_months,
                now_utc=now_utc,
            ),
            limit=top_k,
            strategy=strategy,
        )
        pyq_branch = _run_branch_query(
            client,
            collection,
            dense_vec,
            sparse_vec,
            build_qdrant_filter(source_type="pyq", subject_filter=subject_filter),
            limit=3,
            strategy=strategy,
        )
        return _merge_dedup([ncert_branch, ca_branch, pyq_branch])
