"""Docling-based NCERT PDF parser preserving two-column layouts, tables, and section hierarchy."""

import logging
from pathlib import Path
from typing import Optional

from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption

from app.core.schemas import ChunkPayload, GSPaper, SubjectType
from app.db.qdrant import make_chunk_id

logger = logging.getLogger(__name__)

SUBJECT_TO_DEFAULT_GS: dict[SubjectType, Optional[GSPaper]] = {
    "polity": "GS2",
    "economy": "GS3",
    "history": "GS1",
    "geography": "GS1",
    "environment": "GS3",
    "general": "GS1",
}


def create_ncert_converter(do_ocr: bool = False, do_table_structure: bool = True) -> DocumentConverter:
    """Build a reusable Docling DocumentConverter tuned for digital NCERT textbooks."""
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = do_ocr
    pipeline_options.do_table_structure = do_table_structure
    if do_table_structure:
        pipeline_options.table_structure_options.mode = TableFormerMode.FAST
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )


def _extract_sorted_page_numbers(chunk) -> list[int]:
    """Safely extract deduplicated sorted page numbers from Docling chunk.meta.doc_items."""
    pages: set[int] = set()
    meta = getattr(chunk, "meta", None)
    doc_items = getattr(meta, "doc_items", None) if meta is not None else None
    if not doc_items:
        return []

    for item in doc_items:
        provs = getattr(item, "prov", None) or []
        for prov in provs:
            page_no = getattr(prov, "page_no", None)
            if isinstance(page_no, int):
                pages.add(page_no)
    return sorted(pages)


def parse_ncert_pdf(
    pdf_path: str | Path,
    class_level: int,
    subject: SubjectType,
    chapter: str,
    gs_paper: Optional[GSPaper] = None,
    max_tokens: int = 512,
    book_title: Optional[str] = None,
    converter: Optional[DocumentConverter] = None,
    chunker: Optional[HybridChunker] = None,
) -> list[ChunkPayload]:
    """Parse an NCERT PDF with Docling DocumentConverter + HybridChunker into ChunkPayloads."""
    path = Path(pdf_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"NCERT PDF not found: {path}")

    resolved_gs: Optional[GSPaper] = gs_paper or SUBJECT_TO_DEFAULT_GS.get(subject)
    prefix = book_title or f"Class {class_level} {subject.capitalize()}"
    title = f"{prefix} - {chapter}"

    logger.info("Converting NCERT PDF with Docling: %s", path.name)
    active_converter = converter or create_ncert_converter()
    result = active_converter.convert(path)
    doc = result.document

    active_chunker = chunker or HybridChunker(max_tokens=max_tokens, merge_peers=True)
    chunks: list[ChunkPayload] = []

    for idx, raw_chunk in enumerate(active_chunker.chunk(dl_doc=doc)):
        contextualized_text = active_chunker.contextualize(chunk=raw_chunk).strip()
        if len(contextualized_text) < 40:
            continue

        page_numbers = _extract_sorted_page_numbers(raw_chunk)
        source_key = f"ncert::class{class_level}::{subject}::{path.stem}::{idx}"
        payload = ChunkPayload(
            chunk_id=make_chunk_id(source_key, contextualized_text),
            text=contextualized_text,
            source_type="ncert",
            title=title,
            subject=subject,
            gs_paper=resolved_gs,
            class_level=class_level,
            chapter=chapter,
            page_numbers=page_numbers,
        )
        chunks.append(payload)

    logger.info("Extracted %d contextualized chunks from %s", len(chunks), path.name)
    return chunks
