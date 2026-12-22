"""FastAPI application entrypoint with lifespan Qdrant lock management and CORS."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.chat import router as chat_router
from app.api.routes.health import router as health_router
from app.core.config import Settings, settings as default_settings
from app.core.tracing import init_tracing
from app.db.qdrant import create_qdrant_client, ensure_collection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(cfg: Settings | None = None) -> FastAPI:
    active_settings = cfg or default_settings

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = active_settings
        init_tracing(enabled=active_settings.ENABLE_PHOENIX_TRACING)

        client = create_qdrant_client(active_settings)
        ensure_collection(
            client=client,
            collection_name=active_settings.QDRANT_COLLECTION,
            dense_size=active_settings.DENSE_VECTOR_SIZE,
        )
        app.state.qdrant_client = client
        logger.info(
            "UPSC RAG backend started (qdrant_mode=%s, collection=%s, mock=%s)",
            active_settings.qdrant_mode,
            active_settings.QDRANT_COLLECTION,
            active_settings.USE_MOCK_RAG,
        )
        try:
            yield
        finally:
            logger.info("Closing Qdrant client to release local storage lock...")
            client.close()
            app.state.qdrant_client = None

    app = FastAPI(
        title="UPSC RAG Assistant API",
        version="0.1.0",
        description="100% Local Portfolio-Grade UPSC RAG Assistant (FastAPI + Qdrant Local + FastEmbed + Gemini)",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(chat_router)

    return app


app = create_app()
