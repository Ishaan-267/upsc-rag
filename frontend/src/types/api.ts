/**
 * Exact 1:1 TypeScript mirror of backend/app/core/schemas.py.
 * Never modify this file without updating schemas.py (and vice versa).
 */

export type SourceType = "ncert" | "current_affairs" | "pyq";
export type QueryMode = "auto" | "ncert_only" | "current_affairs_only" | "pyq_practice";
export type QueryIntent = "static" | "current_affairs" | "hybrid" | "pyq_practice";
export type SubjectType =
  | "polity"
  | "economy"
  | "history"
  | "geography"
  | "environment"
  | "general";
export type GSPaper = "GS1" | "GS2" | "GS3" | "GS4" | "Prelims";

export interface ChunkPayload {
  chunk_id: string;
  text: string;
  source_type: SourceType;
  title: string;
  subject: SubjectType;
  gs_paper?: GSPaper | null;
  class_level?: number | null;
  chapter?: string | null;
  page_numbers: number[];
  publish_date?: string | null;
  publish_timestamp?: number | null;
  source_url?: string | null;
  exam_year?: number | null;
}

export interface ChatRequest {
  query: string;
  mode?: QueryMode;
  subject_filter?: SubjectType | null;
  recency_months?: number | null;
}

export interface Citation {
  index: number;
  chunk_id: string;
  source_type: SourceType;
  title: string;
  excerpt: string;
  gs_paper?: GSPaper | null;
  class_level?: number | null;
  chapter?: string | null;
  page_numbers: number[];
  publish_date?: string | null;
  exam_year?: number | null;
  source_url?: string | null;
  relevance_score: number;
}

export interface ChatResponse {
  answer: string;
  query_intent: QueryIntent;
  gs_papers: GSPaper[];
  citations: Citation[];
  grounded: boolean;
  latency_ms: number;
  estimated_cost_usd: number;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  qdrant_mode: "local" | "cloud";
  collection_name: string;
  indexed_points: number;
}
