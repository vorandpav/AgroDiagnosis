"""HTTP consult submission."""

import io
import json
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from PIL import Image

from src.app import app
from src.exceptions import QueueFullError
from src.schemas import ConsultResponse


@pytest.fixture
async def consult_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[AsyncClient]:
    """App client with a fake broker and no gateway key unless a test sets one."""
    monkeypatch.setenv("TASK_STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr("src.services.health.probe_mlflow_tracking", lambda _uri: None)

    broker = Mock()
    broker.connect = AsyncMock()
    broker.close = AsyncMock()
    broker.declare_queue = AsyncMock()
    broker.publish = AsyncMock()
    monkeypatch.setattr("src.app.create_broker", lambda _settings: broker)

    pool = Mock()
    database = Mock()
    database.pool = pool
    database.declare_table = AsyncMock()
    database.close = AsyncMock()
    monkeypatch.setattr("src.app.create_database", AsyncMock(return_value=database))

    async with LifespanManager(app):
        app.state.broker = broker
        app.state.db_pool = pool
        app.state.settings = app.state.settings.model_copy(
            update={"task_storage_dir": tmp_path, "llm_api_key": ""}
        )
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as http:
            yield http


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (1, 1), color=(1, 2, 3)).save(buffer, format="PNG")
    return buffer.getvalue()


def _allow_gateway() -> None:
    app.state.settings = app.state.settings.model_copy(update={"llm_api_key": "test-key"})


async def test_post_consult_rejects_an_empty_file(consult_client: AsyncClient) -> None:
    """An empty upload is a client error."""
    response = await consult_client.post(
        "/api/v1/consult",
        files={"file": ("leaf.png", b"", "image/png")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"]


async def test_post_consult_rejects_a_long_note(consult_client: AsyncClient) -> None:
    """A note past 2000 characters is a client error."""
    response = await consult_client.post(
        "/api/v1/consult",
        data={"note": "а" * 2001},
        files={"file": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 400


async def test_post_consult_requires_a_gateway_key(
    consult_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured key is required before the agent runs."""

    async def explode(*args: object, **kwargs: object) -> ConsultResponse:
        del args, kwargs
        raise AssertionError("run_consult was called")

    monkeypatch.setattr("src.api.consult.run_consult", explode)
    response = await consult_client.post(
        "/api/v1/consult",
        files={"file": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "LLM gateway is not configured"


async def test_post_consult_returns_a_rejection(
    consult_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A domain rejection is HTTP 200 with the consult body."""
    _allow_gateway()
    payload = json.loads(Path("tests/fixtures/consult_rejected.json").read_text(encoding="utf-8"))
    expected = ConsultResponse.model_validate(payload)

    async def reject(*args: object, **kwargs: object) -> ConsultResponse:
        del args, kwargs
        return expected

    monkeypatch.setattr("src.api.consult.run_consult", reject)
    response = await consult_client.post(
        "/api/v1/consult",
        files={"file": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "rejected"


async def test_post_consult_maps_a_full_queue(
    consult_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full inference queue is the same 503 envelope as POST /tasks."""
    _allow_gateway()

    async def full(*args: object, **kwargs: object) -> ConsultResponse:
        del args, kwargs
        raise QueueFullError("Task queue hard limit rejected publish")

    monkeypatch.setattr("src.api.consult.run_consult", full)
    response = await consult_client.post(
        "/api/v1/consult",
        files={"file": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Task queue is full"}
    assert response.headers["retry-after"]
