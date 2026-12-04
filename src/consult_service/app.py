"""Consult-service application: guide index, broker, and the agent route."""

import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response

from src import config, logging_config, telemetry
from src.consult_service.guides import load_guide_index
from src.consult_service.routes import router
from src.db.database import create_database
from src.db.task_results import initialize_results
from src.messaging.broker import (
    create_broker,
    dead_letter_queue,
    evaluate_dead_letter_queue,
    evaluate_task_queue,
    task_queue,
)

log = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Assemble the consult process."""
    settings = config.get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Load the guide index and connect to Postgres and RabbitMQ."""
        logging_config.setup_logging(settings.log_level)
        telemetry.setup_telemetry(settings.inference_min_seconds)
        app.state.settings = settings
        app.state.guide_index = load_guide_index(settings.guides_dir)

        database = await create_database(settings)
        await database.declare_table(initialize_results)
        app.state.db_pool = database.pool

        broker = create_broker(settings)
        await broker.connect()
        await broker.declare_queue(dead_letter_queue(settings))
        await broker.declare_queue(task_queue(settings))
        await broker.declare_queue(evaluate_dead_letter_queue(settings))
        await broker.declare_queue(evaluate_task_queue(settings))
        app.state.broker = broker
        log.info("Consult service started")
        try:
            yield
        finally:
            await broker.close()
            await database.close()
            log.info("Consult service shut down")

    app = FastAPI(title="AgroDiagnosis consult", version=settings.version, lifespan=lifespan)

    @app.middleware("http")
    async def bind_request_id(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Keep the API request id on consult logs."""
        incoming = request.headers.get("x-request-id")
        request_id = incoming if incoming else uuid.uuid4().hex[:8]
        token = logging_config.REQUEST_ID.set(request_id)
        try:
            response = await call_next(request)
        finally:
            logging_config.REQUEST_ID.reset(token)
        response.headers["X-Request-ID"] = request_id
        return response

    app.include_router(router)

    @app.get("/healthz")
    async def healthz(_request: Request) -> PlainTextResponse:
        """Return ok once the process is accepting consults."""
        return PlainTextResponse("ok")

    return app


app = create_app()
