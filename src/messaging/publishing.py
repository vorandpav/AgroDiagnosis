"""Publish InferenceTask messages with distinct overload policies."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import AsyncIterator
from enum import StrEnum

from aio_pika.exceptions import DeliveryError
from faststream.rabbit import RabbitBroker, RabbitQueue

from src.config import Settings
from src.exceptions import QueueFullError
from src.logging_config import task_id_context
from src.messaging.broker import evaluate_task_queue, queue_depth, task_queue
from src.schemas import InferenceTask
from src.telemetry import (
    one_task_trace,
    queue_wait_span,
    record_publish_nack,
    record_published_task,
    record_queue_wait_seconds,
)

log = logging.getLogger(__name__)

TASK_ID_HEADER = "x-task-id"
_NO_PUBLISH_DEADLINE = math.inf


class _QueuePressure(StrEnum):
    """Why a batch publish is waiting before the next attempt."""

    SOFT_LIMIT = "queue_soft_limit"
    BROKER_REJECT = "queue_reject"


async def _ensure_below_soft_limit(
    broker: RabbitBroker,
    settings: Settings,
    queue_name: str,
) -> None:
    """Block batch publishers when depth reaches the soft watermark."""
    depth = await queue_depth(broker, queue_name)
    if depth >= settings.task_queue_soft_limit:
        raise QueueFullError(
            f"{queue_name} soft limit reached ({depth}>={settings.task_queue_soft_limit})"
        )


def _task_headers(task: InferenceTask) -> dict[str, str]:
    """Return the correlation header carried with every task publish."""
    return {TASK_ID_HEADER: str(task.task_id)}


def _raise_if_deadline_passed(deadline: float, timeout_seconds: float) -> None:
    """Raise TimeoutError once the shared evaluation deadline has passed."""
    if asyncio.get_running_loop().time() >= deadline:
        raise TimeoutError(f"Evaluation timed out after {timeout_seconds:g} seconds")


async def _wait_for_capacity(
    settings: Settings,
    queue_name: str,
    deadline: float,
    pressure: _QueuePressure,
) -> None:
    """Sleep until the next publish attempt or the deadline."""
    with queue_wait_span() as span:
        span.add_event(pressure.value)
        log.info(
            "%s pressure; retrying in %.3fs",
            queue_name,
            settings.publish_retry_delay_seconds,
        )
        _raise_if_deadline_passed(deadline, settings.evaluation_timeout_seconds)
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError(
                f"Evaluation timed out after {settings.evaluation_timeout_seconds:g} seconds"
            )
        await asyncio.sleep(min(settings.publish_retry_delay_seconds, remaining))


async def _publish_task(
    broker: RabbitBroker,
    task: InferenceTask,
    settings: Settings,
    queue: RabbitQueue,
) -> None:
    """Publish one task; only the hard broker limit may reject it."""
    with task_id_context(str(task.task_id)):
        try:
            await broker.publish(
                task,
                queue=queue,
                message_id=str(task.task_id),
                correlation_id=str(task.task_id),
                headers=_task_headers(task),
                persist=True,
                mandatory=True,
                timeout=settings.publish_timeout_seconds,
            )
        except DeliveryError as exc:
            log.warning("%s hard limit rejected publish", queue.name)
            raise QueueFullError(f"{queue.name} hard limit rejected publish") from exc


async def publish_inference_task(
    broker: RabbitBroker,
    task: InferenceTask,
    settings: Settings,
) -> None:
    """Publish a user task; only the hard broker limit may reject it."""
    await _publish_task(broker, task, settings, task_queue(settings))


async def _publish_with_backoff(
    broker: RabbitBroker,
    task: InferenceTask,
    settings: Settings,
    queue: RabbitQueue,
    *,
    deadline: float,
) -> AsyncIterator[_QueuePressure]:
    """Yield each wait cause until the broker accepts the task."""
    queue_name = queue.name
    while True:
        _raise_if_deadline_passed(deadline, settings.evaluation_timeout_seconds)
        try:
            await _ensure_below_soft_limit(broker, settings, queue_name)
        except QueueFullError:
            await _wait_for_capacity(settings, queue_name, deadline, _QueuePressure.SOFT_LIMIT)
            yield _QueuePressure.SOFT_LIMIT
            continue
        try:
            await _publish_task(broker, task, settings, queue)
        except QueueFullError:
            await _wait_for_capacity(settings, queue_name, deadline, _QueuePressure.BROKER_REJECT)
            yield _QueuePressure.BROKER_REJECT
            continue
        return


async def publish_inference_task_with_backoff(
    broker: RabbitBroker,
    task: InferenceTask,
    settings: Settings,
) -> None:
    """Publish a batch task; wait while soft watermark or hard reject blocks."""
    with task_id_context(str(task.task_id)), one_task_trace():
        async for pressure in _publish_with_backoff(
            broker,
            task,
            settings,
            task_queue(settings),
            deadline=_NO_PUBLISH_DEADLINE,
        ):
            record_queue_wait_seconds(settings.publish_retry_delay_seconds)
            if pressure is _QueuePressure.BROKER_REJECT:
                record_publish_nack()
        record_published_task()


async def publish_evaluate_task_with_backoff(
    broker: RabbitBroker,
    task: InferenceTask,
    settings: Settings,
    *,
    deadline: float,
) -> None:
    """Publish an evaluation task until the shared evaluation deadline."""
    with task_id_context(str(task.task_id)), one_task_trace():
        async for _pressure in _publish_with_backoff(
            broker,
            task,
            settings,
            evaluate_task_queue(settings),
            deadline=deadline,
        ):
            continue
