"""Singleton wrappers for local ONNX FastEmbed dense (BGE) and BM25 sparse models."""

import logging
from functools import lru_cache
from typing import Sequence

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import models

from app.core.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_dense_model(model_name: str = settings.DENSE_MODEL_NAME) -> TextEmbedding:
    logger.info("Loading FastEmbed dense model: %s", model_name)
    return TextEmbedding(model_name=model_name)


@lru_cache(maxsize=1)
def get_sparse_model(model_name: str = settings.SPARSE_MODEL_NAME) -> SparseTextEmbedding:
    logger.info("Loading FastEmbed sparse model: %s", model_name)
    return SparseTextEmbedding(model_name=model_name)


def _to_qdrant_sparse(sparse_emb) -> models.SparseVector:
    return models.SparseVector(
        indices=sparse_emb.indices.tolist(),
        values=sparse_emb.values.tolist(),
    )


def embed_documents(
    texts: Sequence[str],
    batch_size: int = 32,
) -> tuple[list[list[float]], list[models.SparseVector]]:
    """Compute dense and BM25 sparse vectors for a batch of document texts."""
    if not texts:
        return [], []

    dense_model = get_dense_model()
    sparse_model = get_sparse_model()

    dense_vectors = [vec.tolist() for vec in dense_model.embed(texts, batch_size=batch_size)]
    sparse_vectors = [
        _to_qdrant_sparse(vec) for vec in sparse_model.embed(texts, batch_size=batch_size)
    ]
    return dense_vectors, sparse_vectors


def embed_query(query: str) -> tuple[list[float], models.SparseVector]:
    """Compute dense and BM25 sparse vectors for a single search query."""
    dense_model = get_dense_model()
    sparse_model = get_sparse_model()

    dense_vec = next(iter(dense_model.query_embed(query))).tolist()
    sparse_vec = _to_qdrant_sparse(next(iter(sparse_model.query_embed(query))))
    return dense_vec, sparse_vec
