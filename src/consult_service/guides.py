"""Split growing-guide pages and search them with TF-IDF."""

from __future__ import annotations

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.schemas import GuideChunk, GuideHit, GuideSection

_HEADINGS: dict[str, GuideSection] = {
    "cause": GuideSection.identity,
    "pathogen": GuideSection.identity,
    "symptoms": GuideSection.symptoms,
    "symptoms and signs": GuideSection.symptoms,
    "biology": GuideSection.conditions,
    "favorable conditions": GuideSection.conditions,
    "conditions": GuideSection.conditions,
    "cultural control": GuideSection.cultural,
    "cultural controls": GuideSection.cultural,
    "cultural practices": GuideSection.cultural,
    "management": GuideSection.cultural,
    "management of rust": GuideSection.cultural,
    "disease development and symptoms": GuideSection.symptoms,
    "identification": GuideSection.symptoms,
    "chemical control": GuideSection.chemical,
    "chemical controls": GuideSection.chemical,
    "pesticide": GuideSection.chemical,
}

_MIN_BODY = 40
_INLINE_BODY = 40


def separate_inline_headings(page: str) -> str:
    """Put a known heading on its own line when the body follows on that line."""
    lines: list[str] = []
    headings = sorted(_HEADINGS, key=len, reverse=True)
    for line in page.splitlines():
        words = line.split()
        lowered = " ".join(word.lower() for word in words)
        placed = False
        for heading in headings:
            heading_words = heading.split()
            if not lowered.startswith(heading):
                continue
            if lowered == heading:
                break
            if not lowered.startswith(f"{heading} "):
                continue
            body = " ".join(words[len(heading_words) :])
            if len(body) < _INLINE_BODY:
                break
            lines.append(" ".join(words[: len(heading_words)]))
            lines.append(body)
            placed = True
            break
        if not placed:
            lines.append(line)
    return "\n".join(lines)


def chunk_prefix(crop: str, disease: str, section: GuideSection, pathogen: str) -> str:
    """Return the header line stored at the start of every chunk."""
    return (
        f"{crop} / {disease} / {section.value}. Host: {crop}. Disease: {disease}. "
        f"Pathogen: {pathogen}."
    )


def split_guide_text(
    page: str,
    *,
    source_url: str,
    crop: str,
    disease: str,
    pathogen: str,
) -> list[GuideChunk]:
    """Split a plain-text guide page on known headings."""
    bodies: dict[GuideSection, list[str]] = {}
    current: GuideSection | None = None
    for line in page.splitlines():
        heading = _HEADINGS.get(" ".join(line.strip().lower().split()).rstrip(":"))
        if heading is not None:
            current = heading
            bodies.setdefault(current, [])
            continue
        if current is None:
            continue
        stripped = line.strip()
        if stripped:
            bodies[current].append(stripped)
    chunks: list[GuideChunk] = []
    for section in GuideSection:
        parts = bodies.get(section, [])
        body = " ".join(parts).strip()
        if len(body) < _MIN_BODY:
            continue
        text = f"{chunk_prefix(crop, disease, section, pathogen)}\n{body}"
        chunks.append(
            GuideChunk(
                source_url=source_url,
                crop=crop,
                disease=disease,
                section=section,
                pathogen=pathogen,
                text=text,
            )
        )
    return chunks


class GuideIndex:
    """In-memory TF-IDF index over guide chunks."""

    def __init__(self, chunks: list[GuideChunk]) -> None:
        self._chunks = list(chunks)
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self._matrix = (
            self._vectorizer.fit_transform([chunk.text for chunk in self._chunks])
            if self._chunks
            else None
        )

    def search(self, query: str, k: int) -> list[GuideHit]:
        """Return up to k chunks with a positive cosine score, best first."""
        phrase = query.strip()
        if not phrase or k < 1 or self._matrix is None:
            return []
        scores = linear_kernel(self._vectorizer.transform([phrase]), self._matrix).ravel()
        order = scores.argsort()[::-1]
        hits: list[GuideHit] = []
        for position in order:
            score = float(scores[int(position)])
            if score <= 0:
                break
            chunk = self._chunks[int(position)]
            hits.append(
                GuideHit(
                    source_url=chunk.source_url,
                    crop=chunk.crop,
                    disease=chunk.disease,
                    section=chunk.section,
                    text=chunk.text,
                    score=score,
                )
            )
            if len(hits) == k:
                break
        return hits


_HEADER_KEYS = ("source_url", "crop", "disease", "section", "pathogen")


def chunk_filename(chunk: GuideChunk) -> str:
    """Return a stable file name for one chunk."""
    crop = _slug(chunk.crop)
    disease = _slug(chunk.disease)
    return f"{crop}__{disease}__{chunk.section.value}.txt"


def write_chunk(directory: Path, chunk: GuideChunk) -> Path:
    """Write one chunk in the on-disk header format."""
    directory.mkdir(parents=True, exist_ok=True)
    header = "\n".join(
        (
            f"source_url: {chunk.source_url}",
            f"crop: {chunk.crop}",
            f"disease: {chunk.disease}",
            f"section: {chunk.section.value}",
            f"pathogen: {chunk.pathogen}",
        )
    )
    path = directory / chunk_filename(chunk)
    path.write_text(f"{header}\n\n{chunk.text}\n", encoding="utf-8")
    return path


def load_chunks(directory: Path) -> list[GuideChunk]:
    """Read chunk files. A missing directory is an empty corpus."""
    if not directory.is_dir():
        return []
    chunks: list[GuideChunk] = []
    for path in sorted(directory.glob("*.txt")):
        chunks.append(_read_chunk(path))
    return chunks


def load_guide_index(directory: Path) -> GuideIndex:
    """Build an index from the chunk directory."""
    return GuideIndex(load_chunks(directory))


def _slug(value: str) -> str:
    """Return a lowercase file-name token."""
    cleaned = "".join(char.lower() if char.isalnum() else "-" for char in value)
    return "-".join(part for part in cleaned.split("-") if part)


def _read_chunk(path: Path) -> GuideChunk:
    """Parse one chunk file."""
    raw = path.read_text(encoding="utf-8")
    header, text = raw.split("\n\n", maxsplit=1)
    fields: dict[str, str] = {}
    for line in header.splitlines():
        key, value = line.split(": ", maxsplit=1)
        fields[key] = value
    missing = [key for key in _HEADER_KEYS if key not in fields]
    if missing:
        raise RuntimeError(f"Guide file {path.name} is missing {missing[0]}")
    return GuideChunk(
        source_url=fields["source_url"],
        crop=fields["crop"],
        disease=fields["disease"],
        section=GuideSection(fields["section"]),
        pathogen=fields["pathogen"],
        text=text.strip("\n"),
    )
