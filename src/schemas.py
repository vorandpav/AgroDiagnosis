"""Application API Pydantic contracts and response schemas."""

from enum import StrEnum
from pathlib import PurePosixPath
from typing import Self
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator


class HelloResponse(BaseModel):
    """Response schema for the root endpoint."""

    message: str = Field(default="Hello, world!", description="Welcome greeting message.")
    app: str = Field(description="Name of the application.")
    version: str = Field(description="Application semantic version.")


class LivenessResponse(BaseModel):
    """Response model for the lightweight liveness probe."""

    status: str = Field(default="ok", description="Process liveness indicator.")


class VersionResponse(BaseModel):
    """Response model for the application version endpoint."""

    version: str = Field(description="Application version.")


class HealthStatus(StrEnum):
    """Health status of an individual application dependency."""

    healthy = "healthy"
    unavailable = "unavailable"


class ReportStatus(StrEnum):
    """Overall status of the application in the health report."""

    ok = "ok"
    degraded = "degraded"


class DependencyHealth(BaseModel):
    """Health status and details of a single dependency."""

    status: HealthStatus
    detail: str | None = Field(default=None, description="Status detail or error message.")


class HealthReport(BaseModel):
    """Summary health report encompassing all application dependencies."""

    status: ReportStatus
    dependencies: dict[str, DependencyHealth]


class InferenceResult(BaseModel):
    """Result of a single model forward pass."""

    label: str = Field(description="Predicted plant/disease class.")
    confidence: float = Field(description="Softmax probability of the predicted class.")


class TaskAccepted(BaseModel):
    """Acknowledge that a task was accepted into the inference queue."""

    task_id: UUID


class InferenceTask(BaseModel):
    """Define an inference command for an image in shared storage."""

    task_id: UUID
    image_path: str = Field(min_length=1, max_length=1024)

    @field_validator("image_path")
    @classmethod
    def validate_image_path(cls, value: str) -> str:
        """Validate a relative POSIX path within task storage."""
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("image_path must be relative to task storage")
        if "\\" in value or ":" in value or "\x00" in value:
            raise ValueError("image_path must use portable POSIX path components")
        return value


class TaskResult(BaseModel):
    """Define the persisted result of task processing."""

    task_id: UUID
    prediction: InferenceResult
    model_ref: str = Field(description="Registry reference used for this task (name@alias).")
    model_version: str = Field(description="Model version used for this task.")
    processing_seconds: float = Field(ge=0, allow_inf_nan=False)


class PublicationReport(BaseModel):
    """Summarize confirmed publications for a batch."""

    task_count: int = Field(ge=0)
    elapsed_seconds: float = Field(gt=0, allow_inf_nan=False)

    @property
    def tasks_per_second(self) -> float:
        """Return the measured publication rate."""
        return self.task_count / self.elapsed_seconds


class EvaluationRequest(BaseModel):
    """Input schema for an uploaded labelled test dataset."""

    dataset_name: str = Field(min_length=1, max_length=100, pattern=r"^[\w .-]+$")
    archive: bytes = Field(min_length=1)


class EvaluationBatchPrepared(BaseModel):
    """Images extracted to task storage and ready for queue publication."""

    dataset_name: str
    dataset_sha256: str
    tasks: list[InferenceTask] = Field(min_length=1)


class EvaluationMetrics(BaseModel):
    """Metrics over classes present in predictions or ground truth."""

    accuracy: float = Field(ge=0, le=1)
    precision_macro: float = Field(ge=0, le=1)
    recall_macro: float = Field(ge=0, le=1)
    f1_macro: float = Field(ge=0, le=1)


class EvaluationPrediction(BaseModel):
    """Ground truth and prediction for a single image."""

    path: str
    sha256: str
    expected: str
    predicted: str
    confidence: float = Field(ge=0, le=1)


class EvaluationReport(BaseModel):
    """Evaluation report for MLflow without the original images."""

    dataset_name: str
    dataset_sha256: str
    model: str
    model_version: str
    metrics: EvaluationMetrics
    labels: list[str]
    confusion_matrix: list[list[int]]
    predictions: list[EvaluationPrediction]


class EvaluationTrackingStatus(BaseModel):
    """Machine-readable outcome of MLflow logging for an evaluation."""

    status: str = Field(description="recorded or unavailable")
    message: str | None = Field(
        default=None,
        description="Human-readable detail when tracking failed after metrics were computed.",
    )


class EvaluationResponse(BaseModel):
    """Response schema containing evaluation metrics and tracking identifiers."""

    dataset_name: str
    dataset_sha256: str
    sample_count: int = Field(gt=0)
    model: str
    model_version: str
    metrics: EvaluationMetrics
    run_id: str | None = None
    tracking: EvaluationTrackingStatus = Field(
        default_factory=lambda: EvaluationTrackingStatus(status="recorded")
    )


class EvaluationError(BaseModel):
    """Response schema containing a stable error code and a readable message."""

    status: str
    message: str


class EvaluationFlowResult(BaseModel):
    """HTTP envelope produced by the evaluation orchestration service."""

    status_code: int
    response: EvaluationResponse | None = None
    error: EvaluationError | None = None


class GuideSection(StrEnum):
    """Section of a growing-guide page stored in the TF-IDF index."""

    identity = "identity"
    symptoms = "symptoms"
    conditions = "conditions"
    cultural = "cultural"
    chemical = "chemical"


class GuideHit(BaseModel):
    """One retrieved growing-guide fragment."""

    source_url: str
    crop: str
    disease: str
    section: GuideSection
    text: str
    score: float = Field(ge=0)


class GuideChunk(BaseModel):
    """One indexed section of a growing guide."""

    source_url: str
    crop: str
    disease: str
    section: GuideSection
    pathogen: str
    text: str


class ConsultStatus(StrEnum):
    """Outcome of a consult from the user's point of view."""

    rejected = "rejected"
    diagnosed = "diagnosed"


class AdviceStatus(StrEnum):
    """Whether treatment text is allowed for one leaf."""

    withheld = "withheld"
    cited = "cited"


class LeafBox(BaseModel):
    """Normalized leaf box, origin at the top-left of the original photo."""

    x_min: float = Field(ge=0, le=1)
    y_min: float = Field(ge=0, le=1)
    x_max: float = Field(ge=0, le=1)
    y_max: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def area_is_positive(self) -> Self:
        """Reject a reversed or zero-area box."""
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("leaf box must have positive area")
        return self


class LeafView(BaseModel):
    """One leaf drawn on the consult image."""

    index: int = Field(ge=0)
    bbox: LeafBox
    label: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    advice: AdviceStatus
    model_version: str = Field(min_length=1)


class ConsultResponse(BaseModel):
    """Body of a completed consult, including a domain rejection."""

    status: ConsultStatus
    message: str = Field(min_length=1)
    annotated_image_base64: str | None = None
    leaves: list[LeafView] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    citations: list[GuideHit] = Field(default_factory=list)

    @model_validator(mode="after")
    def status_matches_payload(self) -> Self:
        """Keep the rejected and diagnosed shapes apart."""
        if self.status is ConsultStatus.rejected:
            if (
                self.annotated_image_base64 is not None
                or self.leaves
                or self.queries
                or self.citations
            ):
                raise ValueError("rejected consult carries only a message")
            return self
        if not self.annotated_image_base64 or not self.leaves:
            raise ValueError("diagnosed consult carries an image and at least one leaf")
        return self
