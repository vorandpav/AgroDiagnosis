"""Consult agent loop with a scripted gateway client."""

import base64
import io
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from src.config import Settings
from src.consult_service.agent import _answer_and_sources, run_consult
from src.consult_service.guides import GuideIndex
from src.consult_service.llm import ChatTurn, ToolCall
from src.schemas import (
    AdviceStatus,
    ConsultStatus,
    GuideHit,
    GuideSection,
    LeafBox,
    LeafView,
)


class ScriptedChat:
    """Return prepared turns and keep the messages it was shown."""

    def __init__(self, turns: list[ChatTurn]) -> None:
        self._turns = list(turns)
        self.seen: list[list[dict[str, object]]] = []

    def complete(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
    ) -> ChatTurn:
        del tools
        self.seen.append(messages)
        if not self._turns:
            raise AssertionError("no scripted turn left")
        return self._turns.pop(0)


class RecordingGuides(GuideIndex):
    """Record search phrases and return one fixed hit."""

    def __init__(self) -> None:
        super().__init__([])
        self.queries: list[str] = []

    def search(self, query: str, k: int) -> list[GuideHit]:
        del k
        self.queries.append(query)
        return [
            GuideHit(
                source_url="https://example.test/leaf-mold",
                crop="Tomato",
                disease="Leaf mold",
                section=GuideSection.cultural,
                text="Avoid overhead irrigation.",
                score=0.5,
            )
        ]


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), "green").save(buffer, format="PNG")
    return buffer.getvalue()


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        task_storage_dir=tmp_path,
        consult_confidence_threshold=0.70,
        consult_max_leaves=32,
        consult_max_searches=4,
        llm_api_key="test-key",
        database_url="postgresql://postgres:postgres@127.0.0.1:59999/agrodiagnosis",
    )


def _leaf() -> LeafView:
    return LeafView(
        index=0,
        bbox=LeafBox(x_min=0.1, y_min=0.1, x_max=0.8, y_max=0.8),
        label="Tomato/Leaf_mold",
        confidence=0.91,
        advice=AdviceStatus.cited,
        model_version="3",
    )


def _submit_turn() -> ChatTurn:
    return ChatTurn(
        tool_calls=[
            ToolCall(
                call_id="submit",
                name="submit_leaves",
                arguments=json.dumps(
                    {"leaves": [{"x_min": 0.1, "y_min": 0.1, "x_max": 0.8, "y_max": 0.8}]}
                ),
            )
        ]
    )


def test_sources_block_drops_hits_the_answer_did_not_use() -> None:
    """The page lists a guide only when the answer names its URL."""
    apple = GuideHit(
        source_url="https://example.test/apple",
        crop="Apple",
        disease="Cedar apple rust",
        section=GuideSection.symptoms,
        text="Cedar hosts the rust.",
        score=0.2,
    )
    corn = GuideHit(
        source_url="https://example.test/corn",
        crop="Corn",
        disease="Common rust",
        section=GuideSection.symptoms,
        text="Rust pustules on corn.",
        score=0.07,
    )
    message, used = _answer_and_sources(
        "Это ржавчина яблони.\n\nSOURCES:\nhttps://example.test/apple",
        [apple, corn],
    )
    assert message == "Это ржавчина яблони."
    assert used == [apple]


async def test_reject_does_not_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejection tool call stores nothing and returns the reason."""

    async def explode(*args: object, **kwargs: object) -> list[LeafView]:
        del args, kwargs
        raise AssertionError("crops were published")

    monkeypatch.setattr("src.consult_service.agent.diagnose_crops", explode)
    chat = ScriptedChat(
        [
            ChatTurn(
                tool_calls=[
                    ToolCall(
                        call_id="1",
                        name="reject_upload",
                        arguments='{"reason": "На фото не лист."}',
                    )
                ]
            )
        ]
    )
    response = await run_consult(
        _png_bytes(),
        "leaf.png",
        "",
        _settings(tmp_path),
        Mock(),
        Mock(),
        RecordingGuides(),
        chat,
    )
    assert response.status is ConsultStatus.rejected
    assert response.message == "На фото не лист."
    assert response.annotated_image_base64 is None


async def test_submit_then_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A boxed leaf is diagnosed, then one English search is cited."""

    async def crops(*args: object, **kwargs: object) -> list[LeafView]:
        del args, kwargs
        return [_leaf()]

    monkeypatch.setattr("src.consult_service.agent.diagnose_crops", crops)
    chat = ScriptedChat(
        [
            _submit_turn(),
            ChatTurn(
                tool_calls=[
                    ToolCall(
                        call_id="search",
                        name="search_growing_guides",
                        arguments='{"query": "tomato leaf mold greenhouse"}',
                    )
                ]
            ),
            ChatTurn(
                content=(
                    "Держите листья сухими.\n\n"
                    "SOURCES:\n"
                    "https://example.test/leaf-mold\n"
                    "https://example.test/corn"
                )
            ),
        ]
    )
    response = await run_consult(
        _png_bytes(),
        "leaf.png",
        "теплица",
        _settings(tmp_path),
        Mock(),
        Mock(),
        RecordingGuides(),
        chat,
    )
    assert response.status is ConsultStatus.diagnosed
    assert response.queries == ["tomato leaf mold greenhouse"]
    assert response.citations[0].disease == "Leaf mold"
    assert response.annotated_image_base64 is not None
    Image.open(io.BytesIO(base64.b64decode(response.annotated_image_base64)))
    assert "image_url" not in json.dumps(chat.seen[1])


class _ExplainFails(ScriptedChat):
    """Return the submit turn, then fail the explanation call."""

    def complete(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
    ) -> ChatTurn:
        del tools
        self.seen.append(messages)
        if self._turns:
            return self._turns.pop(0)
        raise RuntimeError("gateway down")


async def test_explanation_failure_keeps_the_diagnosis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gateway failure after the crops still returns the diagnosis."""

    async def crops(*args: object, **kwargs: object) -> list[LeafView]:
        del args, kwargs
        return [_leaf()]

    monkeypatch.setattr("src.consult_service.agent.diagnose_crops", crops)
    chat = _ExplainFails([_submit_turn()])
    response = await run_consult(
        _png_bytes(),
        "leaf.png",
        "",
        _settings(tmp_path),
        Mock(),
        Mock(),
        RecordingGuides(),
        chat,
    )
    assert response.status is ConsultStatus.diagnosed
    assert response.message == "Диагноз готов, справочник сейчас недоступен."
    assert response.queries == []
    assert response.citations == []


async def test_cited_answer_without_search_still_cites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cited leaf that answers with text still gets one guide search."""

    async def crops(*args: object, **kwargs: object) -> list[LeafView]:
        del args, kwargs
        return [_leaf().model_copy(update={"label": "Apple/Apple_scab"})]

    monkeypatch.setattr("src.consult_service.agent.diagnose_crops", crops)
    note = "теплица, поливаю по листьям"
    chat = ScriptedChat(
        [
            _submit_turn(),
            ChatTurn(content="Держите листья сухими."),
            ChatTurn(content="Всё ещё без поиска."),
        ]
    )
    guides = RecordingGuides()
    response = await run_consult(
        _png_bytes(),
        "leaf.png",
        note,
        _settings(tmp_path),
        Mock(),
        Mock(),
        guides,
        chat,
    )
    assert response.status is ConsultStatus.diagnosed
    assert response.message == "Держите листья сухими."
    assert response.queries == ["apple scab"]
    assert guides.queries == response.queries
    assert response.citations == []
    nudge = json.dumps(chat.seen[-1], ensure_ascii=False)
    assert "search_growing_guides" in nudge
    assert response.queries[0] in nudge


async def test_too_many_leaves_fails_after_two_tool_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two over-cap submit calls stop the loop."""

    async def explode(*args: object, **kwargs: object) -> list[LeafView]:
        del args, kwargs
        raise AssertionError("crops were published")

    monkeypatch.setattr("src.consult_service.agent.diagnose_crops", explode)
    arguments = json.dumps(
        {"leaves": [{"x_min": 0.0, "y_min": 0.0, "x_max": 0.1, "y_max": 0.1}] * 33}
    )
    chat = ScriptedChat(
        [
            ChatTurn(tool_calls=[ToolCall(call_id="1", name="submit_leaves", arguments=arguments)]),
            ChatTurn(tool_calls=[ToolCall(call_id="2", name="submit_leaves", arguments=arguments)]),
        ]
    )
    with pytest.raises(RuntimeError):
        await run_consult(
            _png_bytes(),
            "leaf.png",
            "",
            _settings(tmp_path),
            Mock(),
            Mock(),
            RecordingGuides(),
            chat,
        )
