from typing import Literal, Optional
from pydantic import BaseModel, Field

SourceType = Literal["ncert", "current_affairs", "pyq"]
QueryMode = Literal["auto", "ncert_only", "current_affairs_only", "pyq_practice"]
QueryIntent = Literal["static", "current_affairs", "hybrid", "pyq_practice"]
SubjectType = Literal["polity", "economy", "history", "geography", "environment", "general"]
GSPaper = Literal["GS1", "GS2", "GS3", "GS4", "Prelims"]


class ChunkPayload(BaseModel):
    chunk_id: str                                # Deterministic UUID5 from source + content hash
    text: str                                    # Contextualized chunk text including section headings
    source_type: SourceType
    title: str                                   # e.g., "Class 11 Polity - Ch 4: Executive" or PIB headline
    subject: SubjectType = "general"
    gs_paper: Optional[GSPaper] = None           # Syllabus mapping tag
    # NCERT-specific (None for non-NCERT)
    class_level: Optional[int] = None            # e.g., 11, 12
    chapter: Optional[str] = None
    page_numbers: list[int] = Field(default_factory=list)
    # Current Affairs-specific (None for non-CA)
    publish_date: Optional[str] = None           # ISO "YYYY-MM-DD" for UI display
    publish_timestamp: Optional[int] = None      # Unix epoch seconds for Qdrant Range filtering
    source_url: Optional[str] = None
    # PYQ-specific (None for non-PYQ)
    exam_year: Optional[int] = None              # e.g., 2023


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    mode: QueryMode = "auto"
    subject_filter: Optional[SubjectType] = None
    recency_months: Optional[int] = Field(default=12, ge=1, le=60)


class Citation(BaseModel):
    index: int                                   # 1-based index matching [1], [2] in answer
    chunk_id: str
    source_type: SourceType
    title: str
    excerpt: str                                 # Clean snippet displayed in SourcePanel
    gs_paper: Optional[GSPaper] = None
    class_level: Optional[int] = None
    chapter: Optional[str] = None
    page_numbers: list[int] = Field(default_factory=list)
    publish_date: Optional[str] = None
    exam_year: Optional[int] = None
    source_url: Optional[str] = None
    relevance_score: float


class ChatResponse(BaseModel):
    answer: str                                  # Markdown containing inline [1], [2] markers
    query_intent: QueryIntent
    gs_papers: list[GSPaper] = Field(default_factory=list)
    citations: list[Citation]
    grounded: bool                               # False if below reranker threshold
    latency_ms: int
    estimated_cost_usd: float = 0.0


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    qdrant_mode: Literal["local", "cloud"]
    collection_name: str
    indexed_points: int
