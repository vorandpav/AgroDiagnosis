"""Forward a consult upload to the consult process."""

from __future__ import annotations

import httpx

from src.config import Settings
from src.logging_config import REQUEST_ID


class ConsultUnavailableError(Exception):
    """The consult process did not answer."""


async def post_consult(
    settings: Settings,
    image_bytes: bytes,
    filename: str | None,
    note: str,
) -> httpx.Response:
    """POST the photo and note to the consult service."""
    url = f"{settings.consult_service_url.rstrip('/')}/consult"
    timeout = settings.consult_timeout_seconds + 60
    headers: dict[str, str] = {}
    request_id = REQUEST_ID.get()
    if request_id:
        headers["X-Request-ID"] = request_id
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            return await client.post(
                url,
                files={"file": (filename or "upload.jpg", image_bytes)},
                data={"note": note},
                headers=headers,
            )
        except httpx.HTTPError as exc:
            raise ConsultUnavailableError("Consult service is unavailable") from exc
