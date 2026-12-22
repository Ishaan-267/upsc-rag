"""Qdrant client factory and collection management (Local On-Disk default + Cloud fallback)."""

import logging
import uuid
from typing import Literal

from qdrant_client import QdrantClient, models

from app.core.config import Settings, settings as default_settings

logger = logging.getLogger(__name__)

UPSC_UUID_NAMESPACE = uuid.UUID("7f3d5a12-4c9b-4e82-9a1d-2b6e8c3f1045")


def make_chunk_id(source_key: str, content: str) -> str:
    """Create a deterministic UUID5 chunk ID from source metadata and chunk text."""
    return str(uuid.uuid5(UPSC_UUID_NAMESPACE, f"{source_key}::{content.strip()}"))


def deterministic_point_id(chunk_id: str) -> str:
    """Ensure a valid deterministic UUID string for Qdrant point IDs."""
    try:
        return str(uuid.UUID(chunk_id))
    except ValueError:
        return str(uuid.uuid5(UPSC_UUID_NAMESPACE, chunk_id))


def get_qdrant_mode(cfg: Settings = default_settings) -> Literal["local", "cloud"]:
    return "cloud" if cfg.QDRANT_URL else "local"


def create_qdrant_client(cfg: Settings = default_settings) -> QdrantClient:
    """Instantiate QdrantClient in Local On-Disk mode (default) or Qdrant Cloud mode."""
    if cfg.QDRANT_URL:
        logger.info("Connecting to Qdrant Cloud at %s", cfg.QDRANT_URL)
        return QdrantClient(url=cfg.QDRANT_URL, api_key=cfg.QDRANT_API_KEY)

    local_path = cfg.QDRANT_LOCAL_PATH.resolve()
    local_path.mkdir(parents=True, exist_ok=True)
    logger.info("Opening Qdrant Local On-Disk storage at %s", local_path)
    return QdrantClient(path=str(local_path))


def ensure_collection(
    client: QdrantClient,
    collection_name: str = default_settings.QDRANT_COLLECTION,
    dense_size: int = default_settings.DENSE_VECTOR_SIZE,
) -> None:
    """Create the hybrid dense + BM25 sparse Qdrant collection if it does not exist."""
    if client.collection_exists(collection_name):
        logger.debug("Qdrant collection '%s' already exists.", collection_name)
        return

    logger.info(
        "Creating Qdrant collection '%s' (dense=%d COSINE, bm25=IDF).",
        collection_name,
        dense_size,
    )
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(
                size=dense_size,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            )
        },
    )


def get_indexed_points_count(
    client: QdrantClient,
    collection_name: str = default_settings.QDRANT_COLLECTION,
) -> int:
    """Return exact indexed point count in the collection, or 0 if unavailable."""
    if not client.collection_exists(collection_name):
        return 0
    result = client.count(collection_name=collection_name, exact=True)
    return int(result.count)
