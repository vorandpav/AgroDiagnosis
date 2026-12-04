"""Download guide pages and write one chunk file per section."""

from __future__ import annotations

import html
import re
import urllib.request
from pathlib import Path

from src.consult_service.guides import separate_inline_headings, split_guide_text, write_chunk
from src.consult_service.sources import GUIDE_SOURCES

_ARTICLE_START = frozenset(
    {
        "cause",
        "pathogen",
        "symptoms",
        "symptoms and signs",
        "biology",
        "favorable conditions",
        "conditions",
        "identification",
        "disease development and symptoms",
    }
)

_ROOT = Path(__file__).resolve().parents[2]
_OUT = _ROOT / "knowledge" / "guides"


def html_to_text(page: str) -> str:
    """Drop scripts and tags, keeping heading lines as their own lines."""
    stripped = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", page)
    stripped = re.sub(r"(?i)<br\s*/?>", "\n", stripped)
    stripped = re.sub(r"(?i)</(p|div|h1|h2|h3|li|tr)>", "\n", stripped)
    stripped = re.sub(r"(?s)<[^>]+>", " ", stripped)
    text = html.unescape(stripped)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    page = "\n".join(line for line in lines if line)
    return _start_at_article(separate_inline_headings(page))


def _start_at_article(page: str) -> str:
    """Drop site navigation that sits above the disease article."""
    lines = page.splitlines()
    cause_at: int | None = None
    first_at: int | None = None
    for index, line in enumerate(lines):
        normalized = " ".join(line.strip().lower().split()).rstrip(":")
        if normalized == "cause":
            cause_at = index
            break
        if first_at is None and normalized in _ARTICLE_START and normalized != "pathogen":
            first_at = index
    start = cause_at if cause_at is not None else first_at
    if start is None:
        return page
    return "\n".join(lines[start:])


def fetch_text(url: str) -> str:
    """Download one guide page as text."""
    request = urllib.request.Request(url, headers={"User-Agent": "AgroDiagnosisGuideIngest/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = response.read()
    return html_to_text(payload.decode("utf-8", errors="replace"))


def main() -> None:
    """Write chunk files for every HTML source."""
    for source in GUIDE_SOURCES:
        page = fetch_text(source.url)
        chunks = split_guide_text(
            page,
            source_url=source.url,
            crop=source.crop,
            disease=source.disease,
            pathogen=source.pathogen,
        )
        for chunk in chunks:
            write_chunk(_OUT, chunk)
        print(f"{source.disease}: {len(chunks)} chunks")


if __name__ == "__main__":
    main()
