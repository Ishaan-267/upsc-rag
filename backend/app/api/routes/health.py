"""Health check endpoint reporting Qdrant mode and live indexed chunk count."""

import logging
from fastapi import APIRouter, Request

from app.core.config import Settings
from app.core.schemas import HealthResponse
from app.db.qdrant import get_indexed_points_count, get_qdrant_mode

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    cfg: Settings = request.app.state.settings
    client = getattr(request.app.state, "qdrant_client", None)
    qdrant_mode = get_qdrant_mode(cfg)

    if client is None:
        return HealthResponse(
            status="degraded",
            qdrant_mode=qdrant_mode,
            collection_name=cfg.QDRANT_COLLECTION,
            indexed_points=0,
        )

    try:
        indexed_points = get_indexed_points_count(client, cfg.QDRANT_COLLECTION)
        return HealthResponse(
            status="ok",
            qdrant_mode=qdrant_mode,
            collection_name=cfg.QDRANT_COLLECTION,
            indexed_points=indexed_points,
        )
    except Exception as exc:
        logger.exception("Health check failed while querying Qdrant: %s", exc)
        return HealthResponse(
            status="degraded",
            qdrant_mode=qdrant_mode,
            collection_name=cfg.QDRANT_COLLECTION,
            indexed_points=0,
        )
