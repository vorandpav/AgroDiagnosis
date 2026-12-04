"""Publish leaf crops on the existing inference queue."""

from __future__ import annotations

import io
from pathlib import Path
from uuid import uuid4

import asyncpg
from faststream.rabbit import RabbitBroker
from PIL import Image

from src.config import Settings
from src.db.task_results import wait_for_task_results
from src.exceptions import QueueFullError
from src.messaging.publishing import publish_inference_task
from src.schemas import InferenceTask, LeafBox, LeafView
from src.services.consult_images import advice_for_confidence, crop_box, pad_box


async def diagnose_crops(
    image: Image.Image,
    boxes: list[LeafBox],
    settings: Settings,
    broker: RabbitBroker,
    pool: asyncpg.Pool,
) -> list[LeafView]:
    """Crop every box, publish it, and return leaves in the same order."""
    consult_id = uuid4()
    stored: list[tuple[LeafBox, InferenceTask, Path]] = []
    for index, box in enumerate(boxes):
        crop = crop_box(image, pad_box(box, settings.consult_bbox_padding))
        buffer = io.BytesIO()
        crop.save(buffer, format="PNG")
        relative = Path("consult") / str(consult_id) / f"{index}.png"
        absolute = (settings.task_storage_dir / relative).resolve()
        root = settings.task_storage_dir.resolve()
        if not absolute.is_relative_to(root):
            raise ValueError("Crop path escapes task storage")
        absolute.parent.mkdir(parents=True, exist_ok=True)
        absolute.write_bytes(buffer.getvalue())
        task = InferenceTask(task_id=uuid4(), image_path=relative.as_posix())
        try:
            await publish_inference_task(broker, task, settings)
        except QueueFullError:
            absolute.unlink(missing_ok=True)
            raise
        stored.append((box, task, absolute))
    found = await wait_for_task_results(
        pool,
        [task.task_id for _, task, _ in stored],
        timeout_seconds=settings.consult_timeout_seconds,
    )
    leaves: list[LeafView] = []
    for box, task, _path in stored:
        result = found[task.task_id]
        leaves.append(
            LeafView(
                index=len(leaves),
                bbox=box,
                label=result.prediction.label,
                confidence=result.prediction.confidence,
                advice=advice_for_confidence(
                    result.prediction.confidence,
                    settings.consult_confidence_threshold,
                ),
                model_version=result.model_version,
            )
        )
    return leaves
