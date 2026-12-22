"""Idempotent CLI indexer for NCERT PDFs, official PIB/PRS RSS feeds, and UPSC PYQ JSON files.

IMPORTANT (Local Qdrant Lock Safety):
Stop `uvicorn` before running this CLI in Qdrant Local On-Disk mode.
"""

import argparse
import concurrent.futures
import json
import logging
import os
import re
from pathlib import Path
from typing import Optional, Sequence

from docling.chunking import HybridChunker
from qdrant_client import QdrantClient, models

from app.core.config import Settings, settings as default_settings
from app.core.schemas import ChunkPayload, GSPaper, SubjectType
from app.db.qdrant import (
    create_qdrant_client,
    deterministic_point_id,
    ensure_collection,
    get_indexed_points_count,
)
from app.services.embeddings import embed_documents
from ingestion.ncert_parser import create_ncert_converter, parse_ncert_pdf
from ingestion.pib_scraper import fetch_official_current_affairs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Official NCERT textbook code metadata mapping for batch directory ingestion
NCERT_BOOK_CATALOG: dict[str, tuple[int, SubjectType, GSPaper, str]] = {
    "keec1": (11, "economy", "GS3", "Class 11 Economy (Indian Economic Development)"),
    "kegy2": (11, "geography", "GS1", "Class 11 Geography (Fundamentals of Physical Geography)"),
    "keps1": (11, "polity", "GS2", "Class 11 Polity (Political Theory)"),
    "keps2": (11, "polity", "GS2", "Class 11 Polity (Indian Constitution at Work)"),
    "kesy1": (11, "general", "GS1", "Class 11 Sociology (Introducing Sociology)"),
    "leec1": (12, "economy", "GS3", "Class 12 Economy (Introductory Macroeconomics)"),
    "leec2": (12, "economy", "GS3", "Class 12 Economy (Introductory Microeconomics)"),
    "legy1": (12, "geography", "GS1", "Class 12 Geography (Fundamentals of Human Geography)"),
    "leps1": (12, "polity", "GS2", "Class 12 Polity (Contemporary World Politics)"),
    "leps2": (12, "polity", "GS2", "Class 12 Polity (Politics in India Since Independence)"),
    "lesy1": (12, "general", "GS1", "Class 12 Sociology (Indian Society)"),
}

_CHAPTER_PDF_RE = re.compile(r"^([a-z]{4}\d)(\d{2})\.pdf$", re.IGNORECASE)


def upsert_chunks(
    client: QdrantClient,
    chunks: Sequence[ChunkPayload],
    collection_name: str = default_settings.QDRANT_COLLECTION,
    batch_size: int = 32,
) -> int:
    """Embed (dense + BM25) and idempotently upsert ChunkPayloads into Qdrant."""
    if not chunks:
        logger.warning("No chunks provided to upsert.")
        return 0

    total_upserted = 0
    for start in range(0, len(chunks), batch_size):
        batch = list(chunks[start : start + batch_size])
        texts = [c.text for c in batch]
        dense_vecs, sparse_vecs = embed_documents(texts, batch_size=batch_size)

        points = [
            models.PointStruct(
                id=deterministic_point_id(chunk.chunk_id),
                vector={
                    "dense": dense_vec,
                    "bm25": sparse_vec,
                },
                payload=chunk.model_dump(),
            )
            for chunk, dense_vec, sparse_vec in zip(batch, dense_vecs, sparse_vecs, strict=True)
        ]

        client.upsert(collection_name=collection_name, points=points, wait=True)
        total_upserted += len(points)
        logger.info("Upserted batch of %d points (%d/%d).", len(points), total_upserted, len(chunks))

    return total_upserted


def load_pyq_json(pyq_path: str | Path) -> list[ChunkPayload]:
    """Load and validate a JSON array of PYQ entries into ChunkPayload instances."""
    path = Path(pyq_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"PYQ JSON file not found: {path}")

    raw_items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError("PYQ JSON must contain a top-level list of objects.")

    chunks: list[ChunkPayload] = []
    for item in raw_items:
        item.setdefault("source_type", "pyq")
        chunks.append(ChunkPayload.model_validate(item))
    return chunks


def discover_ncert_chapter_pdfs(
    ncert_dir: str | Path,
    prefixes: Optional[list[str]] = None,
) -> list[tuple[Path, int, SubjectType, GSPaper, str, str]]:
    """Discover chapter PDFs (skipping prelims/glossary files) and resolve NCERT metadata."""
    directory = Path(ncert_dir).resolve()
    if not directory.exists():
        raise FileNotFoundError(f"NCERT directory not found: {directory}")

    allowed = {p.lower() for p in prefixes} if prefixes else None
    discovered: list[tuple[Path, int, SubjectType, GSPaper, str, str]] = []

    for pdf_path in sorted(directory.glob("*.pdf")):
        match = _CHAPTER_PDF_RE.match(pdf_path.name)
        if not match:
            continue
        code = match.group(1).lower()
        ch_num = int(match.group(2))
        if allowed is not None and code not in allowed:
            continue
        if code not in NCERT_BOOK_CATALOG:
            logger.warning("Skipping unrecognized NCERT code '%s' (%s)", code, pdf_path.name)
            continue
        class_level, subject, gs_paper, book_title = NCERT_BOOK_CATALOG[code]
        chapter_label = f"Chapter {ch_num}"
        discovered.append((pdf_path, class_level, subject, gs_paper, book_title, chapter_label))

    return discovered


_WORKER_CONVERTER = None
_WORKER_CHUNKER = None


def _init_pdf_worker() -> None:
    """Initialize one Docling converter & HybridChunker per worker process (no Qdrant access)."""
    global _WORKER_CONVERTER, _WORKER_CHUNKER
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    _WORKER_CONVERTER = create_ncert_converter(do_ocr=False, do_table_structure=True)
    _WORKER_CHUNKER = HybridChunker(max_tokens=512, merge_peers=True)


def _parse_single_target_worker(
    target: tuple[str, int, SubjectType, GSPaper, str, str],
) -> tuple[str, list[dict]]:
    pdf_path_str, class_level, subject, gs_paper, book_title, chapter_label = target
    chunks = parse_ncert_pdf(
        pdf_path=pdf_path_str,
        class_level=class_level,
        subject=subject,
        chapter=chapter_label,
        gs_paper=gs_paper,
        book_title=book_title,
        converter=_WORKER_CONVERTER,
        chunker=_WORKER_CHUNKER,
    )
    return Path(pdf_path_str).name, [c.model_dump() for c in chunks]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest NCERT PDFs, official PIB/PRS RSS feeds, or UPSC PYQ JSON into Qdrant."
    )
    parser.add_argument("--ncert", type=str, help="Path to a single NCERT PDF file.")
    parser.add_argument(
        "--ncert-dir",
        type=str,
        help="Directory of official NCERT chapter PDFs (auto-mapped via NCERT book codes).",
    )
    parser.add_argument(
        "--prefixes",
        type=str,
        default=None,
        help="Optional comma-separated NCERT book prefixes to include (e.g., keec1,leec1,keps1,leps2).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel Docling PDF parser workers for --ncert-dir (main process owns Qdrant lock).",
    )
    parser.add_argument("--class-level", type=int, default=11, help="NCERT class level (e.g., 11, 12).")
    parser.add_argument(
        "--subject",
        type=str,
        default="polity",
        choices=["polity", "economy", "history", "geography", "environment", "general"],
        help="UPSC subject tag for single-file NCERT ingestion.",
    )
    parser.add_argument("--chapter", type=str, default="Chapter", help="NCERT chapter label.")
    parser.add_argument("--pib", action="store_true", help="Fetch and index official PIB & PRS RSS feeds.")
    parser.add_argument("--limit", type=int, default=20, help="Max entries per RSS feed when using --pib.")
    parser.add_argument("--pyq", type=str, help="Path to a JSON file containing UPSC PYQ items.")
    return parser


def main(argv: Sequence[str] | None = None, cfg: Settings = default_settings) -> int:
    args = build_arg_parser().parse_args(argv)
    client = create_qdrant_client(cfg)
    total_upserted = 0

    try:
        ensure_collection(
            client=client,
            collection_name=cfg.QDRANT_COLLECTION,
            dense_size=cfg.DENSE_VECTOR_SIZE,
        )

        if args.ncert:
            subject: SubjectType = args.subject
            single_chunks = parse_ncert_pdf(
                pdf_path=args.ncert,
                class_level=args.class_level,
                subject=subject,
                chapter=args.chapter,
            )
            total_upserted += upsert_chunks(client, single_chunks, collection_name=cfg.QDRANT_COLLECTION)

        if args.ncert_dir:
            prefixes = [p.strip() for p in args.prefixes.split(",") if p.strip()] if args.prefixes else None
            targets = discover_ncert_chapter_pdfs(args.ncert_dir, prefixes=prefixes)
            logger.info(
                "Discovered %d NCERT chapter PDFs in %s (workers=%d)",
                len(targets),
                args.ncert_dir,
                args.workers,
            )

            if args.workers > 1 and len(targets) > 1:
                serial_targets = [
                    (str(p), cl, subj, gs, book, ch)
                    for (p, cl, subj, gs, book, ch) in targets
                ]
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=args.workers,
                    initializer=_init_pdf_worker,
                ) as pool:
                    futures = {
                        pool.submit(_parse_single_target_worker, t): t[0]
                        for t in serial_targets
                    }
                    completed = 0
                    for fut in concurrent.futures.as_completed(futures):
                        completed += 1
                        pdf_str = futures[fut]
                        try:
                            fname, raw_chunks = fut.result()
                            ch_chunks = [ChunkPayload.model_validate(d) for d in raw_chunks]
                            up = upsert_chunks(
                                client, ch_chunks, collection_name=cfg.QDRANT_COLLECTION
                            )
                            total_upserted += up
                            logger.info(
                                "[%d/%d] Indexed %d chunks from %s (running total=%d)",
                                completed,
                                len(targets),
                                up,
                                fname,
                                total_upserted,
                            )
                        except Exception as exc:
                            logger.error("Failed to ingest %s: %s", pdf_str, exc)
            else:
                converter = create_ncert_converter(do_ocr=False, do_table_structure=True)
                chunker = HybridChunker(max_tokens=512, merge_peers=True)
                for idx, (pdf_path, class_level, subject, gs_paper, book_title, chapter_label) in enumerate(
                    targets, start=1
                ):
                    logger.info(
                        "[%d/%d] Processing %s (%s - %s)",
                        idx,
                        len(targets),
                        pdf_path.name,
                        book_title,
                        chapter_label,
                    )
                    try:
                        ch_chunks = parse_ncert_pdf(
                            pdf_path=pdf_path,
                            class_level=class_level,
                            subject=subject,
                            chapter=chapter_label,
                            gs_paper=gs_paper,
                            book_title=book_title,
                            converter=converter,
                            chunker=chunker,
                        )
                        total_upserted += upsert_chunks(
                            client, ch_chunks, collection_name=cfg.QDRANT_COLLECTION
                        )
                    except Exception as exc:
                        logger.error("Failed to ingest %s: %s", pdf_path.name, exc)

        if args.pib:
            pib_chunks = fetch_official_current_affairs(limit=args.limit)
            total_upserted += upsert_chunks(client, pib_chunks, collection_name=cfg.QDRANT_COLLECTION)

        if args.pyq:
            pyq_chunks = load_pyq_json(args.pyq)
            total_upserted += upsert_chunks(client, pyq_chunks, collection_name=cfg.QDRANT_COLLECTION)

        total = get_indexed_points_count(client, cfg.QDRANT_COLLECTION)
        print(
            f"Indexed {total_upserted} chunks into '{cfg.QDRANT_COLLECTION}' "
            f"(mode={cfg.qdrant_mode}, total_points={total})."
        )
        return total
    finally:
        client.close()


if __name__ == "__main__":
    main()
