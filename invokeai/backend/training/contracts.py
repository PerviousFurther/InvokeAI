from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from invokeai.backend.model_manager.taxonomy import BaseModelType

_FORBIDDEN_OUTPUT_NAME_CHARS: frozenset[str] = frozenset(':*?"<>|')


class LoRADatasetItem(BaseModel):
    """A single image/caption pair in a LoRA training dataset."""

    image_path: Path
    caption: str = ""
    repeats: int = Field(default=1, ge=1, le=100)


class LoRADatasetSpec(BaseModel):
    """Declarative specification of a LoRA training dataset source."""

    source_type: Literal["directory", "board", "items"]
    directory: Path | None = None
    board_id: str | None = None
    items: list[LoRADatasetItem] = Field(default_factory=list)
    trigger_word: str | None = None
    default_caption: str = ""
    repeats: int = Field(default=1, ge=1, le=100)

    @model_validator(mode="after")
    def validate_source_fields(self) -> LoRADatasetSpec:
        if self.source_type == "directory":
            if self.directory is None:
                raise ValueError("directory is required when source_type is 'directory'")
            if self.board_id is not None or self.items:
                raise ValueError("board_id and items must not be set when source_type is 'directory'")
        elif self.source_type == "board":
            if self.board_id is None or not self.board_id.strip():
                raise ValueError("non-empty board_id is required when source_type is 'board'")
            if self.directory is not None or self.items:
                raise ValueError("directory and items must not be set when source_type is 'board'")
            self.board_id = self.board_id.strip()
        elif self.source_type == "items":
            if not self.items:
                raise ValueError("non-empty items list is required when source_type is 'items'")
            if self.directory is not None or self.board_id is not None:
                raise ValueError("directory and board_id must not be set when source_type is 'items'")
            if self.repeats != 1:
                raise ValueError("repeats must be 1 when source_type is 'items'; set repeats on each item instead")
        return self


class LoRAHyperparameters(BaseModel):
    """Training hyperparameters for LoRA fine-tuning."""

    rank: int = Field(default=16, ge=1, le=256)
    alpha: float = Field(default=16.0, gt=0, le=512.0)
    learning_rate: float = Field(default=1e-4, gt=0, lt=1.0)
    max_train_steps: int = Field(default=500, ge=1, le=100_000)
    batch_size: int = Field(default=1, ge=1, le=64)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=128)
    resolution: int = Field(default=1024, ge=256, le=4096)
    optimizer: Literal["adamw", "adamw8bit", "prodigy"] = "adamw8bit"
    lr_scheduler: Literal["constant", "cosine", "linear"] = "cosine"
    mixed_precision: Literal["auto", "bf16", "fp16", "no"] = "auto"
    seed: int = Field(default=42, ge=0)
    save_every_n_steps: int | None = Field(default=None, ge=1)
    sample_every_n_steps: int | None = Field(default=None, ge=1)
    sample_prompts: list[Annotated[str, Field(max_length=2048)]] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def validate_artifact_counts(self) -> LoRAHyperparameters:
        if self.save_every_n_steps and self.max_train_steps // self.save_every_n_steps > 100:
            raise ValueError("Training accepts up to 100 periodic checkpoints. Increase the save interval.")
        if self.sample_every_n_steps:
            # An empty prompt list samples the first caption once at each interval.
            samples = (self.max_train_steps // self.sample_every_n_steps) * max(1, len(self.sample_prompts))
            if samples > 1000:
                raise ValueError(
                    "Training accepts up to 1000 previews. Increase the sample interval or use fewer prompts."
                )
        return self

    @field_validator("resolution")
    @classmethod
    def validate_resolution_multiple_of_64(cls, value: int) -> int:
        if value % 64 != 0:
            raise ValueError(f"resolution must be a multiple of 64, got {value}")
        return value


class LoRATrainingRequest(BaseModel):
    """Request contract for executing a LoRA training job."""

    base_model_key: str = Field(min_length=1)
    base_model_type: BaseModelType
    output_name: str = Field(min_length=1, max_length=128)
    output_dir: Path
    dataset: LoRADatasetSpec
    hyperparameters: LoRAHyperparameters = Field(default_factory=LoRAHyperparameters)
    queue_id: str | None = Field(default=None, min_length=1, max_length=255)
    auto_install: bool = True

    @field_validator("base_model_key")
    @classmethod
    def validate_base_model_key(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("base_model_key must not be empty or whitespace")
        return stripped

    @field_validator("queue_id")
    @classmethod
    def validate_queue_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("queue_id must not be empty or whitespace")
        return stripped

    @field_validator("output_name")
    @classmethod
    def validate_output_name(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("output_name must not be empty or whitespace")
        if value != value.strip() or value.endswith("."):
            raise ValueError("output_name must not have leading/trailing whitespace or trailing dots")
        if value in {".", ".."} or "/" in value or "\\" in value or ".." in value:
            raise ValueError("output_name must not contain path separators or relative path segments")
        if any(ord(ch) < 32 or ch in _FORBIDDEN_OUTPUT_NAME_CHARS for ch in value):
            raise ValueError("output_name contains invalid or control filename characters")
        return value


class LoRATrainingProgress(BaseModel):
    """Progress snapshot emitted by a LoRA trainer during training."""

    step: int = Field(ge=0)
    total_steps: int = Field(ge=1)
    epoch: int = Field(default=0, ge=0)
    loss: float
    learning_rate: float = Field(ge=0.0)
    eta_seconds: float | None = Field(default=None, ge=0.0)
    sample_image_paths: list[Path] = Field(default_factory=list)
    checkpoint_path: Path | None = None


class LoRATrainingResult(BaseModel):
    """Terminal result returned by a LoRA trainer."""

    output_path: Path | None = None
    base_model_type: BaseModelType
    final_step: int = Field(ge=0)
    loss_history: list[tuple[int, float]] = Field(default_factory=list)
    checkpoint_paths: list[Path] = Field(default_factory=list)
    sample_image_paths: list[Path] = Field(default_factory=list)
    canceled: bool = False

    @model_validator(mode="after")
    def validate_output_path_when_completed(self) -> LoRATrainingResult:
        if not self.canceled and self.output_path is None:
            raise ValueError("output_path is required when training completed without cancellation")
        return self
