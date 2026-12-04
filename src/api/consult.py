"""HTTP API for a plant-photo consult."""

import json
import logging

from fastapi import APIRouter, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from src.api.deps import SettingsDep
from src.schemas import ConsultResponse
from src.services.consult_client import ConsultUnavailableError, post_consult

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1")
_NOTE_LIMIT = 2000


@router.post("/consult", response_model=ConsultResponse)
async def create_consult(
    file: UploadFile,
    settings: SettingsDep,
    note: str = Form(default=""),
) -> ConsultResponse | JSONResponse:
    """Check the upload and forward it to the consult service."""
    if len(note) > _NOTE_LIMIT:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="note must be at most 2000 characters",
        )
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )
    try:
        upstream = await post_consult(settings, image_bytes, file.filename, note)
    except ConsultUnavailableError as exc:
        log.warning("Consult service is unavailable")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Consult service is unavailable",
        ) from exc
    if upstream.status_code == status.HTTP_200_OK:
        try:
            payload = upstream.json()
        except json.JSONDecodeError as exc:
            log.exception("Consult service returned a non-JSON body")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Consult service is unavailable",
            ) from exc
        try:
            return ConsultResponse.model_validate(payload)
        except ValidationError as exc:
            log.exception("Consult service returned an invalid body")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Consult service is unavailable",
            ) from exc
    try:
        body = upstream.json()
    except json.JSONDecodeError as exc:
        log.exception("Consult service returned a non-JSON error")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Consult service is unavailable",
        ) from exc
    detail = body.get("detail") if isinstance(body, dict) else None
    headers: dict[str, str] = {}
    retry_after = upstream.headers.get("retry-after")
    if retry_after:
        headers["Retry-After"] = retry_after
    return JSONResponse(
        status_code=upstream.status_code,
        content={"detail": detail if isinstance(detail, str) else "Consult service failed"},
        headers=headers,
    )
