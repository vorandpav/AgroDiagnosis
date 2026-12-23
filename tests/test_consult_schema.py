"""Consult response contract used by the page and the agent."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.schemas import AdviceStatus, ConsultResponse, ConsultStatus, LeafBox

_FIXTURES = Path(__file__).parent / "fixtures"
_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAA"
    "AABJRU5ErkJggg=="
)


def test_diagnosed_fixture_matches_contract() -> None:
    """A diagnosed payload has a PNG, one leaf, queries, and citations."""
    payload = json.loads((_FIXTURES / "consult_diagnosed.json").read_text(encoding="utf-8"))
    response = ConsultResponse.model_validate(payload)
    assert response.status is ConsultStatus.diagnosed
    assert response.annotated_image_base64 == _PNG
    assert response.leaves[0].advice is AdviceStatus.cited
    assert response.leaves[0].label == "Tomato/Leaf_mold"
    assert response.queries == ["tomato leaf mold greenhouse", "overhead irrigation tomato"]
    assert response.citations[0].section.value == "cultural"
    assert response.citations[0].source_url.startswith("https://")


def test_rejected_fixture_has_no_image_and_no_leaves() -> None:
    """A domain rejection is a message only."""
    payload = json.loads((_FIXTURES / "consult_rejected.json").read_text(encoding="utf-8"))
    response = ConsultResponse.model_validate(payload)
    assert response.status is ConsultStatus.rejected
    assert response.annotated_image_base64 is None
    assert response.leaves == []
    assert response.queries == []
    assert response.citations == []
    assert response.message == "На фото не лист."


def test_leaf_box_requires_positive_area() -> None:
    """A flat or reversed box is not a leaf."""
    with pytest.raises(ValidationError):
        LeafBox(x_min=0.4, y_min=0.2, x_max=0.4, y_max=0.5)
    with pytest.raises(ValidationError):
        LeafBox(x_min=0.8, y_min=0.2, x_max=0.2, y_max=0.5)


def test_diagnosed_response_requires_image_and_leaf() -> None:
    """diagnosed without a picture or a leaf is not a consult result."""
    with pytest.raises(ValidationError):
        ConsultResponse(status=ConsultStatus.diagnosed, message="готово", leaves=[])
    with pytest.raises(ValidationError):
        ConsultResponse(
            status=ConsultStatus.rejected,
            message="нет",
            annotated_image_base64=_PNG,
        )
