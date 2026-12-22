"""Official PIB & PRS Legislative Research RSS/HTML scraper and chunker (zero paywalled sources)."""

import calendar
import logging
import re
from datetime import datetime, timezone
from typing import Optional

import feedparser
import httpx
from bs4 import BeautifulSoup

from app.core.schemas import ChunkPayload, GSPaper, SubjectType
from app.db.qdrant import make_chunk_id

logger = logging.getLogger(__name__)

# Official public government / legislative research feeds only
DEFAULT_OFFICIAL_FEEDS: list[tuple[str, str]] = [
    ("PIB", "https://pib.gov.in/RssMain.aspx?ModId=6&Lang=1&Regid=3"),
    ("PRS", "https://prsindia.org/rss-feed"),
]

SUBJECT_KEYWORDS: dict[SubjectType, tuple[str, ...]] = {
    "polity": (
        "parliament", "constitution", "article ", "supreme court", "governor",
        "bill", "act", "federal", "election", "lok sabha", "rajya sabha",
        "inter-state", "panchayat", "judiciary", "commission",
    ),
    "economy": (
        "rbi", "repo rate", "inflation", "gdp", "fiscal", "budget", "gst",
        "finance commission", "monetary policy", "upi", "digital public infrastructure",
        "msme", "export", "import", "banking", "tax", "sebi",
    ),
    "environment": (
        "climate", "biodiversity", "forest", "renewable", "solar", "carbon",
        "wildlife", "wetland", "pollution", "national park", "net zero", "cop",
    ),
    "geography": (
        "monsoon", "river", "cyclone", "earthquake", "glacier", "irrigation",
        "watershed", "mineral", "coastal",
    ),
    "history": (
        "heritage", "archaeological", "museum", "freedom", "historical", "manuscript",
    ),
}

SUBJECT_TO_GS: dict[SubjectType, GSPaper] = {
    "polity": "GS2",
    "economy": "GS3",
    "environment": "GS3",
    "geography": "GS1",
    "history": "GS1",
    "general": "GS2",
}


def classify_subject_and_gs(text: str) -> tuple[SubjectType, GSPaper]:
    """Rule-based UPSC subject & GS paper mapper for official current affairs releases."""
    lowered = text.lower()
    best_subject: SubjectType = "general"
    best_hits = 0

    for subj, keywords in SUBJECT_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in lowered)
        if hits > best_hits:
            best_hits = hits
            best_subject = subj

    return best_subject, SUBJECT_TO_GS[best_subject]


def clean_html(raw_html: str) -> str:
    """Strip HTML tags and normalize whitespace."""
    soup = BeautifulSoup(raw_html or "", "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def split_words_with_overlap(
    text: str,
    target_words: int = 400,
    overlap_words: int = 60,
) -> list[str]:
    """Split long official releases into ~350-500 word overlapping chunks."""
    words = text.split()
    if not words:
        return []
    if len(words) <= target_words:
        return [" ".join(words)]

    chunks: list[str] = []
    step = max(1, target_words - overlap_words)
    for start in range(0, len(words), step):
        segment = words[start : start + target_words]
        if len(segment) < 35 and chunks:
            chunks[-1] = f"{chunks[-1]} {' '.join(segment)}"
            break
        chunks.append(" ".join(segment))
        if start + target_words >= len(words):
            break
    return chunks


def _parse_entry_timestamp(entry) -> tuple[str, int]:
    """Extract ISO publish_date (YYYY-MM-DD) and UTC epoch publish_timestamp."""
    parsed = getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None)
    if parsed:
        ts = int(calendar.timegm(parsed))
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        return dt.strftime("%Y-%m-%d"), ts
    now = datetime.now(tz=timezone.utc)
    return now.strftime("%Y-%m-%d"), int(now.timestamp())


def fetch_official_current_affairs(
    limit: int = 20,
    feeds: Optional[list[tuple[str, str]]] = None,
    timeout_s: float = 15.0,
) -> list[ChunkPayload]:
    """Fetch, clean, classify, and chunk official PIB & PRS RSS releases."""
    selected_feeds = feeds or DEFAULT_OFFICIAL_FEEDS
    chunks: list[ChunkPayload] = []

    with httpx.Client(
        timeout=timeout_s,
        follow_redirects=True,
        headers={"User-Agent": "UPSC-RAG-Assistant/0.1 (+https://github.com/local-upsc-rag)"},
    ) as http:
        for source_label, feed_url in selected_feeds:
            try:
                resp = http.get(feed_url)
                resp.raise_for_status()
            except Exception as exc:
                logger.warning("Skipping feed %s (%s): %s", source_label, feed_url, exc)
                continue

            parsed_feed = feedparser.parse(resp.text)
            entries = parsed_feed.entries[:limit]
            logger.info("Fetched %d entries from %s", len(entries), source_label)

            for entry in entries:
                raw_title = clean_html(getattr(entry, "title", "") or "Official Release")
                title = f"{source_label}: {raw_title}"
                link = getattr(entry, "link", None)
                summary_html = getattr(entry, "summary", "") or getattr(entry, "description", "")
                body_text = clean_html(summary_html)

                if len(body_text.split()) < 15:
                    body_text = f"{raw_title}. {body_text}".strip()

                publish_date, publish_ts = _parse_entry_timestamp(entry)
                subject, gs_paper = classify_subject_and_gs(f"{raw_title} {body_text}")

                for part_idx, part_text in enumerate(split_words_with_overlap(body_text)):
                    contextualized = f"[{source_label} | {publish_date}] {raw_title}\n\n{part_text}"
                    source_key = f"ca::{source_label}::{link or raw_title}::{part_idx}"
                    chunks.append(
                        ChunkPayload(
                            chunk_id=make_chunk_id(source_key, contextualized),
                            text=contextualized,
                            source_type="current_affairs",
                            title=title,
                            subject=subject,
                            gs_paper=gs_paper,
                            publish_date=publish_date,
                            publish_timestamp=publish_ts,
                            source_url=link,
                        )
                    )

    logger.info("Produced %d official current affairs chunks.", len(chunks))
    return chunks
