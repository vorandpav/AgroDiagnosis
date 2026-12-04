"""The consult process owns the agent, the guide index, and the queue."""

import io
import json
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from PIL import Image

from src.consult_service.app import app
from src.consult_service.guides import GuideIndex
from src.exceptions import QueueFullError
from src.schemas import ConsultResponse


@pytest.fixture
async def consult_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[AsyncClient]:
    """Consult app with a fake broker and no gateway key unless a test sets one."""
    monkeypatch.setenv("TASK_STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("GUIDES_DIR", str(tmp_path))

    broker = Mock()
    broker.connect = AsyncMock()
    broker.close = AsyncMock()
    broker.declare_queue = AsyncMock()
    monkeypatch.setattr("src.consult_service.app.create_broker", lambda _settings: broker)

    database = Mock()
    database.pool = Mock()
    database.declare_table = AsyncMock()
    database.close = AsyncMock()
    monkeypatch.setattr("src.consult_service.app.create_database", AsyncMock(return_value=database))

    async with LifespanManager(app):
        app.state.settings = app.state.settings.model_copy(
            update={"task_storage_dir": tmp_path, "llm_api_key": ""}
        )
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://consult") as http:
            yield http


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (1, 1), color=(1, 2, 3)).save(buffer, format="PNG")
    return buffer.getvalue()


def _allow_gateway() -> None:
    app.state.settings = app.state.settings.model_copy(update={"llm_api_key": "test-key"})


async def test_lifespan_loads_guide_index(consult_service: AsyncClient) -> None:
    """Startup leaves a searchable index on the consult process."""
    del consult_service
    index = app.state.guide_index
    assert isinstance(index, GuideIndex)
    assert isinstance(index.search("leaf mold", k=2), list)


async def test_healthz_keeps_the_api_request_id(consult_service: AsyncClient) -> None:
    """The process reuses the request id the API forwarded."""
    response = await consult_service.get("/healthz", headers={"X-Request-ID": "abcd1234"})
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "abcd1234"


async def test_healthz_is_ok(consult_service: AsyncClient) -> None:
    """The process answers liveness after the index is loaded."""
    response = await consult_service.get("/healthz")
    assert response.status_code == 200
    assert response.text == "ok"


async def test_post_consult_requires_a_gateway_key(consult_service: AsyncClient) -> None:
    """A configured key is required before the agent runs."""
    response = await consult_service.post(
        "/consult",
        files={"file": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "LLM gateway is not configured"


async def test_post_consult_returns_a_rejection(
    consult_service: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A domain rejection is HTTP 200 with the consult body."""
    _allow_gateway()
    payload = json.loads(Path("tests/fixtures/consult_rejected.json").read_text(encoding="utf-8"))
    expected = ConsultResponse.model_validate(payload)

    async def reject(*args: object, **kwargs: object) -> ConsultResponse:
        del args, kwargs
        return expected

    monkeypatch.setattr("src.consult_service.routes.run_consult", reject)
    response = await consult_service.post(
        "/consult",
        files={"file": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "rejected"


async def test_post_consult_maps_a_full_queue(
    consult_service: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full inference queue is the same 503 envelope as POST /tasks."""
    _allow_gateway()

    async def full(*args: object, **kwargs: object) -> ConsultResponse:
        del args, kwargs
        raise QueueFullError("Task queue hard limit rejected publish")

    monkeypatch.setattr("src.consult_service.routes.run_consult", full)
    response = await consult_service.post(
        "/consult",
        files={"file": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Task queue is full"}
    assert response.headers["retry-after"]
