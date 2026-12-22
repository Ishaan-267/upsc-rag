from pathlib import Path
from typing import Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Single source of truth for all UPSC RAG backend configuration."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage (Qdrant Local On-Disk by default; Cloud fallback when QDRANT_URL is set)
    QDRANT_LOCAL_PATH: Path = Path(__file__).resolve().parents[3] / "qdrant_data"
    QDRANT_URL: Optional[str] = None
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_COLLECTION: str = "upsc_corpus"

    # FastEmbed Local ONNX Models
    DENSE_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
    DENSE_VECTOR_SIZE: int = 384
    SPARSE_MODEL_NAME: str = "Qdrant/bm25"
    RERANKER_MODEL_NAME: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Retrieval & Grounding Thresholds
    RERANKER_THRESHOLD: float = 0.25
    TOP_K_PER_BRANCH: int = 10
    FINAL_TOP_K: int = 6

    # LLM Provider (Google Gemini via google-genai SDK)
    LLM_API_KEY: str = ""
    LLM_MODEL: str = "gemini-3.5-flash-lite"

    # Dev / Testing & Observability
    USE_MOCK_RAG: bool = False
    ENABLE_PHOENIX_TRACING: bool = False

    # CORS Origins
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    @field_validator("QDRANT_URL", "QDRANT_API_KEY", mode="before")
    @classmethod
    def empty_str_to_none(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def qdrant_mode(self) -> str:
        return "cloud" if self.QDRANT_URL else "local"


settings = Settings()
