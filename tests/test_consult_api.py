"""The API checks an upload and forwards it to the consult process."""

from __future__ import annotations

import io
import json
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from PIL import Image

from src.app import app
from src.schemas import ConsultResponse


@pytest.fixture
async def consult_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[AsyncClient]:
    """App client whose lifespan does not touch Postgres or RabbitMQ."""
    monkeypatch.setenv("TASK_STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr("src.services.health.probe_mlflow_tracking", lambda _uri: None)

    broker = Mock()
    broker.connect = AsyncMock()
    broker.close = AsyncMock()
    broker.declare_queue = AsyncMock()
    broker.publish = AsyncMock()
    monkeypatch.setattr("src.app.create_broker", lambda _settings: broker)

    database = Mock()
    database.pool = Mock()
    database.declare_table = AsyncMock()
    database.close = AsyncMock()
    monkeypatch.setattr("src.app.create_database", AsyncMock(return_value=database))

    async with LifespanManager(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as http:
            yield http


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (1, 1), color=(1, 2, 3)).save(buffer, format="PNG")
    return buffer.getvalue()


class _Upstream:
    def __init__(
        self,
        status_code: int,
        payload: dict[str, object],
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def json(self) -> dict[str, object]:
        return self._payload


class _Client:
    def __init__(self, upstream: _Upstream) -> None:
        self._upstream = upstream

    async def __aenter__(self) -> _Client:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def post(
        self,
        url: str,
        files: object,
        data: object,
        headers: dict[str, str],
    ) -> _Upstream:
        del url, files, data, headers
        return self._upstream


def _patch_upstream(monkeypatch: pytest.MonkeyPatch, upstream: _Upstream) -> None:
    def _factory(*_args: object, **_kwargs: object) -> _Client:
        return _Client(upstream)

    monkeypatch.setattr("src.services.consult_client.httpx.AsyncClient", _factory)


async def test_post_consult_rejects_an_empty_file(consult_client: AsyncClient) -> None:
    """An empty upload is a client error and is not forwarded."""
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


async def test_post_consult_returns_the_consult_body(
    consult_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A diagnosed or rejected body from the consult process is HTTP 200."""
    payload = json.loads(Path("tests/fixtures/consult_rejected.json").read_text(encoding="utf-8"))
    ConsultResponse.model_validate(payload)
    _patch_upstream(monkeypatch, _Upstream(200, payload))
    response = await consult_client.post(
        "/api/v1/consult",
        files={"file": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "rejected"


async def test_post_consult_passes_a_full_queue(
    consult_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 503 from the consult process keeps its detail and Retry-After."""
    _patch_upstream(
        monkeypatch,
        _Upstream(503, {"detail": "Task queue is full"}, {"retry-after": "5"}),
    )
    response = await consult_client.post(
        "/api/v1/consult",
        files={"file": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Task queue is full"}
    assert response.headers["retry-after"] == "5"


async def test_post_consult_reports_a_down_service(
    consult_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A connection failure is the same 503 envelope as other dependency outages."""

    class _Down:
        async def __aenter__(self) -> _Down:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def post(
            self,
            url: str,
            files: object,
            data: object,
            headers: dict[str, str],
        ) -> _Upstream:
            del url, files, data, headers
            raise httpx.ConnectError("connection refused")

    def _factory(*_args: object, **_kwargs: object) -> _Down:
        return _Down()

    monkeypatch.setattr("src.services.consult_client.httpx.AsyncClient", _factory)
    response = await consult_client.post(
        "/api/v1/consult",
        files={"file": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "Consult service is unavailable"
