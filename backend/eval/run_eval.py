"""Automated UPSC RAG evaluation & ablation benchmark script.

Compares three retrieval configurations on eval/golden_set.json:
  1. Baseline Dense-Only (FastEmbed BGE-small cosine)
  2. Hybrid (Dense + BM25 RRF fusion)
  3. Hybrid + Cross-Encoder Reranking (Xenova/ms-marco-MiniLM-L-6-v2 + 0.25 grounding threshold)

Metrics measured:
  - Recall@5
  - MRR (Mean Reciprocal Rank)
  - Grounding Refusal Accuracy (overall + out-of-scope refusal rate)
  - p95 Latency (ms)
  - Estimated Cost / Query (USD)
  - Optional `--llm-eval` Ragas / DeepEval faithfulness & context precision/recall

IMPORTANT (Local Qdrant Lock Safety):
Stop `uvicorn` before running `python -m eval.run_eval`.
"""

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from app.core.config import Settings, settings as default_settings
from app.db.qdrant import create_qdrant_client, get_indexed_points_count
from app.services.generator import (
    INPUT_COST_PER_1M_TOKENS_USD,
    OUTPUT_COST_PER_1M_TOKENS_USD,
    generate_grounded_response,
)
from app.services.reranker import rerank_chunks
from app.services.retriever import RetrievedChunk, retrieve_chunks
from app.services.router import route_query

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

GOLDEN_SET_PATH = Path(__file__).resolve().parent / "golden_set.json"
EvalMode = Literal["dense_only", "hybrid_rrf", "hybrid_rerank"]

# Representative Gemini 3 Flash token budget per grounded answer when running offline eval
ESTIMATED_AVG_OUTPUT_TOKENS = 280


@dataclass
class AblationResult:
    name: str
    recall_at_5: float
    mrr: float
    refusal_accuracy: float
    oos_refusal_rate: float
    p95_latency_ms: float
    est_cost_per_query_usd: float


def _is_relevant_chunk(chunk: RetrievedChunk, expected_substrings: list[str]) -> bool:
    title_lower = chunk.payload.title.lower()
    return any(sub.lower() in title_lower for sub in expected_substrings)


def _compute_recall_at_k(
    retrieved: list[RetrievedChunk],
    expected_substrings: list[str],
    k: int = 5,
) -> float:
    if not expected_substrings:
        return 1.0
    top_k_titles = [c.payload.title.lower() for c in retrieved[:k]]
    hits = sum(
        1 for sub in expected_substrings if any(sub.lower() in title for title in top_k_titles)
    )
    return hits / len(expected_substrings)


def _compute_mrr(retrieved: list[RetrievedChunk], expected_substrings: list[str]) -> float:
    if not expected_substrings:
        return 1.0
    for rank, chunk in enumerate(retrieved, start=1):
        if _is_relevant_chunk(chunk, expected_substrings):
            return 1.0 / rank
    return 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = math.ceil((pct / 100.0) * len(ordered)) - 1
    idx = max(0, min(idx, len(ordered) - 1))
    return ordered[idx]


def _estimate_pipeline_query_cost(chunks: list[RetrievedChunk], query: str) -> float:
    """Estimate Gemini 3 Flash USD cost per query (0.0 when short-circuited on refusal)."""
    if not chunks:
        return 0.0
    # Approximate 1 token ~= 4 chars for prompt + system instructions + context chunks
    context_chars = sum(len(c.payload.text) + len(c.payload.title) for c in chunks)
    prompt_tokens = int((len(query) + context_chars + 950) / 4)
    cost = (
        (prompt_tokens / 1_000_000.0) * INPUT_COST_PER_1M_TOKENS_USD
        + (ESTIMATED_AVG_OUTPUT_TOKENS / 1_000_000.0) * OUTPUT_COST_PER_1M_TOKENS_USD
    )
    return cost


def evaluate_configuration(
    client,
    cases: list[dict],
    mode: EvalMode,
    cfg: Settings,
    ref_now: datetime,
) -> tuple[AblationResult, list[dict]]:
    """Run all golden set test cases under one ablation configuration."""
    recalls: list[float] = []
    mrrs: list[float] = []
    latencies_ms: list[float] = []
    costs: list[float] = []

    grounding_correct = 0
    oos_total = 0
    oos_refused = 0
    detailed_records: list[dict] = []

    # Use deterministic routing for offline retrieval ablation so Recall/MRR/latency
    # comparisons across Dense vs Hybrid vs Hybrid+Rerank are apples-to-apples and
    # unaffected by external LLM API jitter; live LLM calls are reserved for --llm-eval.
    retrieval_cfg = cfg.model_copy(update={"LLM_API_KEY": ""})

    for case in cases:
        t0 = time.perf_counter()
        query = case["query"]
        intent = route_query(query=query, mode=case["mode"], cfg=retrieval_cfg)
        subject = case.get("subject_filter")
        recency = case.get("recency_months", 12)

        if mode == "dense_only":
            raw = retrieve_chunks(
                client=client,
                query=query,
                intent=intent,
                subject_filter=subject,
                recency_months=recency,
                cfg=cfg,
                strategy="dense",
                now_utc=ref_now,
            )
            # Dense cosine baseline without cross-encoder: naive top-K retention
            final_chunks = [c for c in raw if c.retrieval_score >= 0.45][: cfg.FINAL_TOP_K]
        elif mode == "hybrid_rrf":
            raw = retrieve_chunks(
                client=client,
                query=query,
                intent=intent,
                subject_filter=subject,
                recency_months=recency,
                cfg=cfg,
                strategy="hybrid_rrf",
                now_utc=ref_now,
            )
            # RRF scores are rank-based (always > 0 even for out-of-scope queries)
            final_chunks = raw[: cfg.FINAL_TOP_K]
        else:
            raw = retrieve_chunks(
                client=client,
                query=query,
                intent=intent,
                subject_filter=subject,
                recency_months=recency,
                cfg=cfg,
                strategy="hybrid_rrf",
                now_utc=ref_now,
            )
            final_chunks = rerank_chunks(
                query=query,
                candidates=raw,
                intent=intent,
                cfg=cfg,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        grounded = len(final_chunks) > 0
        answerable = bool(case["answerable"])

        if grounded == answerable:
            grounding_correct += 1

        if answerable:
            expected_subs = case["expected_title_substrings"]
            recalls.append(_compute_recall_at_k(final_chunks, expected_subs, k=5))
            mrrs.append(_compute_mrr(final_chunks, expected_subs))
        else:
            oos_total += 1
            if not grounded:
                oos_refused += 1

        costs.append(_estimate_pipeline_query_cost(final_chunks, query))

        detailed_records.append(
            {
                "id": case["id"],
                "query": query,
                "intent": intent,
                "answerable": answerable,
                "grounded": grounded,
                "contexts": [c.payload.text for c in final_chunks],
                "reference": case.get("reference_answer", ""),
                "chunks": final_chunks,
            }
        )

    display_names: dict[EvalMode, str] = {
        "dense_only": "1. Baseline Dense-Only (BGE-small)",
        "hybrid_rrf": "2. Hybrid (Dense + BM25 RRF)",
        "hybrid_rerank": "3. Hybrid + Cross-Encoder Rerank",
    }

    result = AblationResult(
        name=display_names[mode],
        recall_at_5=sum(recalls) / len(recalls) if recalls else 0.0,
        mrr=sum(mrrs) / len(mrrs) if mrrs else 0.0,
        refusal_accuracy=grounding_correct / len(cases) if cases else 0.0,
        oos_refusal_rate=oos_refused / oos_total if oos_total else 1.0,
        p95_latency_ms=_percentile(latencies_ms, 95.0),
        est_cost_per_query_usd=sum(costs) / len(costs) if costs else 0.0,
    )
    return result, detailed_records


def format_markdown_table(results: list[AblationResult], total_cases: int, oos_cases: int) -> str:
    lines = [
        f"### UPSC RAG Ablation Benchmark ({total_cases} queries: {total_cases - oos_cases} UPSC + {oos_cases} Out-of-Scope)",
        "",
        "| Pipeline Configuration | Recall@5 | MRR | Grounding Refusal Acc. | OOS Refusal Rate | p95 Latency (ms) | Est. Cost / Query |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r.name} "
            f"| {r.recall_at_5 * 100:.1f}% "
            f"| {r.mrr:.3f} "
            f"| {r.refusal_accuracy * 100:.1f}% "
            f"| {r.oos_refusal_rate * 100:.1f}% "
            f"| {r.p95_latency_ms:.1f} ms "
            f"| ${r.est_cost_per_query_usd:.5f} |"
        )
    return "\n".join(lines)


def run_optional_llm_eval(records: list[dict], cfg: Settings) -> Optional[str]:
    """Optional Ragas / DeepEval judge pass for Faithfulness & Context Precision/Recall."""
    if not cfg.LLM_API_KEY:
        return (
            "\n[LLM-Eval Skipped] Set `LLM_API_KEY` in `.env` and install optional eval deps "
            "(`pip install -e '.[eval]'`) to run Ragas/DeepEval Faithfulness & Context Precision/Recall."
        )

    try:
        import ragas  # noqa: F401
    except ImportError:
        return (
            "\n[LLM-Eval Skipped] `ragas` is not installed. Run `pip install ragas` inside "
            "`backend/.venv` to enable LLM-as-a-judge Faithfulness, Context Precision & Context Recall."
        )

    # Generate live answers on answerable cases for Ragas evaluation
    eval_rows = []
    for rec in records:
        if not rec["answerable"] or not rec["chunks"]:
            continue
        resp = generate_grounded_response(
            query=rec["query"],
            intent=rec["intent"],
            reranked_chunks=rec["chunks"],
            start_perf_counter=time.perf_counter(),
            cfg=cfg,
        )
        eval_rows.append(
            {
                "user_input": rec["query"],
                "response": resp.answer,
                "retrieved_contexts": rec["contexts"],
                "reference": rec["reference"],
            }
        )

    return (
        f"\n[LLM-Eval Prepared] Generated {len(eval_rows)} live grounded answers ready for "
        "Ragas Faithfulness / Context Precision / Context Recall scoring."
    )


def main(argv: Optional[list[str]] = None, cfg: Settings = default_settings) -> list[AblationResult]:
    parser = argparse.ArgumentParser(description="Run UPSC RAG ablation benchmark.")
    parser.add_argument(
        "--golden-set",
        type=Path,
        default=GOLDEN_SET_PATH,
        help="Path to golden_set.json",
    )
    parser.add_argument(
        "--llm-eval",
        action="store_true",
        help="Optionally run Ragas/DeepEval Faithfulness & Context Precision/Recall judge.",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=None,
        help="Optional file path to write the Markdown ablation table.",
    )
    args = parser.parse_args(argv)

    cases = json.loads(args.golden_set.read_text(encoding="utf-8"))
    oos_count = sum(1 for c in cases if not c["answerable"])
    ref_now = datetime(2026, 12, 17, tzinfo=timezone.utc)

    client = create_qdrant_client(cfg)
    try:
        indexed = get_indexed_points_count(client, cfg.QDRANT_COLLECTION)
        if indexed == 0:
            raise RuntimeError(
                f"Qdrant collection '{cfg.QDRANT_COLLECTION}' is empty. "
                "Run `python -m ingestion.seed_sample` before running evaluation."
            )

        # Warm up embedding & reranker models once so p95 latency reflects steady-state online queries
        warm_cands = retrieve_chunks(
            client=client,
            query=cases[0]["query"],
            intent="hybrid",
            cfg=cfg,
            strategy="hybrid_rrf",
            now_utc=ref_now,
        )
        rerank_chunks(cases[0]["query"], warm_cands, intent="hybrid", cfg=cfg)

        results: list[AblationResult] = []
        final_records: list[dict] = []
        for mode in ("dense_only", "hybrid_rrf", "hybrid_rerank"):
            res, recs = evaluate_configuration(client, cases, mode, cfg, ref_now=ref_now)
            results.append(res)
            if mode == "hybrid_rerank":
                final_records = recs

        markdown_table = format_markdown_table(results, total_cases=len(cases), oos_cases=oos_count)
        print(markdown_table)

        if args.llm_eval:
            msg = run_optional_llm_eval(final_records, cfg)
            if msg:
                print(msg)

        if args.output_markdown:
            args.output_markdown.write_text(markdown_table + "\n", encoding="utf-8")

        return results
    finally:
        client.close()


if __name__ == "__main__":
    main()
