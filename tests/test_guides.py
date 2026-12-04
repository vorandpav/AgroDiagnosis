"""TF-IDF growing-guide index."""

from pathlib import Path

import pytest

from src.consult_service.guides import (
    GuideIndex,
    chunk_prefix,
    load_chunks,
    load_guide_index,
    split_guide_text,
    write_chunk,
)
from src.consult_service.sources import REQUIRED_DISEASE_NEEDLES
from src.schemas import GuideChunk, GuideSection

_PAGE = """
Site navigation
Cause
Passalora fulva, also called Fulvia fulva and Cladosporium fulvum.
Symptoms
Yellow spots on the upper side of the leaf.
Biology
Relative humidity above 85 percent favors leaf mold in a greenhouse.
Cultural control
Avoid overhead irrigation so leaves dry.
Chemical control
A labeled fungicide can be used on tomato.
"""


def test_prefix_repeats_host_disease_and_pathogen() -> None:
    """The indexed header carries the names TF-IDF would otherwise miss."""
    prefix = chunk_prefix("Tomato", "Leaf mold", GuideSection.cultural, "Passalora fulva")
    assert prefix == (
        "Tomato / Leaf mold / cultural. Host: Tomato. Disease: Leaf mold. "
        "Pathogen: Passalora fulva."
    )


def test_split_guide_text_emits_one_chunk_per_known_heading() -> None:
    """Known headings become sections; page chrome before the first heading is dropped."""
    chunks = split_guide_text(
        _PAGE,
        source_url="https://example.test/leaf-mold",
        crop="Tomato",
        disease="Leaf mold",
        pathogen="Passalora fulva",
    )
    sections = [chunk.section for chunk in chunks]
    assert sections == [
        GuideSection.identity,
        GuideSection.symptoms,
        GuideSection.conditions,
        GuideSection.cultural,
        GuideSection.chemical,
    ]
    cultural = chunks[3]
    assert cultural.text.splitlines()[0] == chunk_prefix(
        "Tomato", "Leaf mold", GuideSection.cultural, "Passalora fulva"
    )
    assert "overhead irrigation" in cultural.text
    assert "Site navigation" not in cultural.text
    assert all(chunk.source_url == "https://example.test/leaf-mold" for chunk in chunks)


def _sample_chunks() -> list[GuideChunk]:
    page = """
Cause
Passalora fulva, also called Fulvia fulva and Cladosporium fulvum, causes tomato leaf mold.
Symptoms
Olive mold grows on the lower surface of yellow leaf spots.
Biology
Relative humidity above 85 percent in a greenhouse favors this fungus.
Cultural control
Avoid overhead irrigation so tomato leaves dry in the greenhouse.
Chemical control
A labeled fungicide such as chlorothalonil is applied to tomato plants.
"""
    return split_guide_text(
        page,
        source_url="https://example.test/leaf-mold",
        crop="Tomato",
        disease="Leaf mold",
        pathogen="Passalora fulva",
    )


def test_overhead_irrigation_ranks_cultural_control_first() -> None:
    """A watering phrase hits the cultural section rather than the fungicide section."""
    hits = GuideIndex(_sample_chunks()).search("overhead irrigation greenhouse", k=4)
    assert hits[0].section is GuideSection.cultural
    assert hits[0].score > 0
    assert all(
        hit.section is not GuideSection.chemical or hit.score < hits[0].score for hit in hits
    )


def test_russian_query_returns_no_hits() -> None:
    """A Russian sentence shares no tokens with the English index."""
    hits = GuideIndex(_sample_chunks()).search("теплица полив по листьям", k=4)
    assert hits == []


def test_blank_query_returns_no_hits() -> None:
    """An empty phrase is not a search."""
    assert GuideIndex(_sample_chunks()).search("   ", k=4) == []


def test_round_trip_chunk_file_is_searchable(tmp_path: Path) -> None:
    """A chunk written to disk is returned by a search of that directory."""
    chunk = _sample_chunks()[3]
    assert chunk.section is GuideSection.cultural
    write_chunk(tmp_path, chunk)
    hits = load_guide_index(tmp_path).search("overhead irrigation", k=2)
    assert hits[0].disease == "Leaf mold"
    assert hits[0].source_url == "https://example.test/leaf-mold"
    assert "overhead irrigation" in hits[0].text


def test_every_disease_label_has_a_guide() -> None:
    """Each non-healthy classifier label has a chunk containing its needles."""
    directory = Path("knowledge/guides")
    if not any(directory.glob("*.txt")):
        pytest.skip("guide corpus is local; run uv run python -m src.scripts.ingest_guides")
    chunks = load_chunks(directory)
    missing: list[str] = []
    for label, needles in REQUIRED_DISEASE_NEEDLES.items():
        found = False
        for chunk in chunks:
            haystack = f"{chunk.crop}\n{chunk.disease}\n{chunk.text}".lower()
            if all(needle in haystack for needle in needles):
                found = True
                break
        if not found:
            missing.append(label)
    assert missing == []
