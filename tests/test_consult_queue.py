"""Crops go through the existing inference queue."""

from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import pytest
from faststream.rabbit import RabbitBroker
from PIL import Image

from src.config import Settings
from src.exceptions import QueueFullError
from src.schemas import AdviceStatus, InferenceResult, InferenceTask, LeafBox, TaskResult
from src.services.consult_queue import diagnose_crops


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        task_storage_dir=tmp_path,
        consult_confidence_threshold=0.70,
        database_url="postgresql://postgres:postgres@127.0.0.1:59999/agrodiagnosis",
    )


def _result(task_id: UUID, label: str, confidence: float) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        prediction=InferenceResult(label=label, confidence=confidence),
        model_ref="agrodiagnosis-plant-disease@champion",
        model_version="3",
        processing_seconds=0.2,
    )


async def test_diagnose_crops_publishes_one_task_per_box(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two boxes become two stored crops and two leaf views."""
    published: list[str] = []

    async def publish(broker: RabbitBroker, task: InferenceTask, settings: Settings) -> None:
        del broker, settings
        published.append(task.image_path)

    async def wait(
        pool: object,
        task_ids: list[UUID],
        *,
        timeout_seconds: float,
    ) -> dict[UUID, TaskResult]:
        del pool, timeout_seconds
        return {
            task_ids[0]: _result(task_ids[0], "Tomato/Leaf_mold", 0.91),
            task_ids[1]: _result(task_ids[1], "Tomato/healthy", 0.40),
        }

    monkeypatch.setattr("src.services.consult_queue.publish_inference_task", publish)
    monkeypatch.setattr("src.services.consult_queue.wait_for_task_results", wait)
    leaves = await diagnose_crops(
        Image.new("RGB", (40, 40), "green"),
        [
            LeafBox(x_min=0.0, y_min=0.0, x_max=0.5, y_max=0.5),
            LeafBox(x_min=0.5, y_min=0.5, x_max=1.0, y_max=1.0),
        ],
        _settings(tmp_path),
        Mock(),
        Mock(),
    )
    assert [leaf.advice for leaf in leaves] == [AdviceStatus.cited, AdviceStatus.withheld]
    assert leaves[0].label == "Tomato/Leaf_mold"
    assert leaves[0].bbox.x_max == 0.5
    assert len(list(tmp_path.rglob("*.png"))) == 2
    assert len(published) == 2


async def test_queue_full_deletes_the_crop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected publish removes the crop that did not enter the queue."""

    async def publish(broker: RabbitBroker, task: InferenceTask, settings: Settings) -> None:
        del broker, task, settings
        raise QueueFullError("Task queue hard limit rejected publish")

    monkeypatch.setattr("src.services.consult_queue.publish_inference_task", publish)
    with pytest.raises(QueueFullError):
        await diagnose_crops(
            Image.new("RGB", (40, 40), "green"),
            [LeafBox(x_min=0.0, y_min=0.0, x_max=0.5, y_max=0.5)],
            _settings(tmp_path),
            Mock(),
            Mock(),
        )
    assert list(tmp_path.rglob("*.png")) == []
