"""HTTP API for a plant-photo consult."""

import logging

from fastapi import APIRouter, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from openai import OpenAI, OpenAIError

from src.api.deps import BrokerDep, GuideIndexDep, PoolDep, SettingsDep
from src.exceptions import QueueFullError
from src.messaging.broker import retry_after_seconds
from src.schemas import ConsultResponse
from src.services.consult_agent import run_consult
from src.services.consult_llm import OpenAIChatCompleter
from src.telemetry import consult_span, record_span_exception

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1")
_NOTE_LIMIT = 2000


@router.post("/consult", response_model=ConsultResponse)
async def create_consult(
    file: UploadFile,
    settings: SettingsDep,
    broker: BrokerDep,
    pool: PoolDep,
    guides: GuideIndexDep,
    note: str = Form(default=""),
) -> ConsultResponse | JSONResponse:
    """Accept a plant photo and an optional growing note."""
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
    if not settings.llm_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM gateway is not configured",
        )
    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    chat = OpenAIChatCompleter(client, settings.llm_model)
    with consult_span() as span:
        try:
            result = await run_consult(
                image_bytes,
                file.filename,
                note,
                settings,
                broker,
                pool,
                guides,
                chat,
            )
        except ValueError as exc:
            record_span_exception(exc)
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except QueueFullError as exc:
            record_span_exception(exc)
            retry_after = str(retry_after_seconds(settings))
            log.warning("Rejecting consult: queue full (Retry-After=%s)", retry_after)
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"detail": "Task queue is full"},
                headers={"Retry-After": retry_after},
            )
        except TimeoutError as exc:
            record_span_exception(exc)
            log.exception("Inference timed out")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Inference timed out",
            ) from exc
        except (OpenAIError, RuntimeError) as exc:
            record_span_exception(exc)
            log.exception("LLM gateway failed")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="LLM gateway failed",
            ) from exc
        span.set_attribute("consult.status", result.status.value)
        span.set_attribute("consult.leaf_count", len(result.leaves))
        span.set_attribute("consult.search_count", len(result.queries))
    log.info(
        "consult finished status=%s leaves=%d searches=%d",
        result.status.value,
        len(result.leaves),
        len(result.queries),
    )
    return result
