from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import ClassVar

from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.training.contracts import (
    LoRADatasetItem,
    LoRATrainingProgress,
    LoRATrainingRequest,
    LoRATrainingResult,
)


class LoRATrainingCanceledError(RuntimeError):
    """Raised when a LoRA training job is canceled cooperatively."""


@dataclass(slots=True)
class LoRATrainingCallbacks:
    """Optional progress reporting and cooperative cancellation hooks for trainers."""

    on_progress: Callable[[LoRATrainingProgress], None] | None = None
    is_canceled: Callable[[], bool] | None = None

    def report_progress(self, progress: LoRATrainingProgress) -> None:
        if self.on_progress is not None:
            self.on_progress(progress)

    def check_canceled(self) -> bool:
        return bool(self.is_canceled()) if self.is_canceled is not None else False


class BaseLoRATrainer(ABC):
    """Abstract base interface for architecture-specific LoRA trainers."""

    supported_base_models: ClassVar[frozenset[BaseModelType]] = frozenset()

    def validate_request(self, request: LoRATrainingRequest) -> None:
        if request.base_model_type not in self.supported_base_models:
            supported = ", ".join(sorted(model.value for model in self.supported_base_models)) or "none"
            raise ValueError(
                f"{type(self).__name__} does not support base model type '{request.base_model_type.value}' "
                f"(supported: {supported})"
            )

    @abstractmethod
    def train(
        self,
        request: LoRATrainingRequest,
        items: list[LoRADatasetItem],
        *,
        callbacks: LoRATrainingCallbacks | None = None,
    ) -> LoRATrainingResult:
        """Execute LoRA training and return the final training result."""


TrainerFactory = type[BaseLoRATrainer] | Callable[[], BaseLoRATrainer]


class LoRATrainerRegistry:
    """Registry mapping `BaseModelType` values to LoRA trainer classes or factories."""

    def __init__(self) -> None:
        self._factories: dict[BaseModelType, TrainerFactory] = {}

    def register(
        self,
        trainer_cls_or_factory: TrainerFactory,
        *,
        base_models: Iterable[BaseModelType] | None = None,
    ) -> None:
        if base_models is not None:
            models = frozenset(base_models)
        elif isinstance(trainer_cls_or_factory, type) and issubclass(trainer_cls_or_factory, BaseLoRATrainer):
            models = trainer_cls_or_factory.supported_base_models
        else:
            declared = getattr(trainer_cls_or_factory, "supported_base_models", None)
            if declared is None:
                raise ValueError(
                    "base_models must be provided when registering a trainer factory without supported_base_models"
                )
            models = frozenset(declared)

        if not models:
            raise ValueError("Trainer must declare at least one supported BaseModelType")

        for model in models:
            if model in self._factories:
                raise ValueError(f"A LoRA trainer is already registered for base model type '{model.value}'")

        for model in models:
            self._factories[model] = trainer_cls_or_factory

    def get(self, base_model_type: BaseModelType) -> BaseLoRATrainer:
        factory = self._factories.get(base_model_type)
        if factory is None:
            raise KeyError(f"No LoRA trainer registered for base model type '{base_model_type.value}'")
        return factory()

    def supported_models(self) -> frozenset[BaseModelType]:
        return frozenset(self._factories.keys())


def resolve_training_queue_id(requested_queue_id: str | None, *, default_queue_id: str = "default") -> str:
    """Resolve the session queue ID for a LoRA training job."""
    normalized_default = default_queue_id.strip()
    if not normalized_default:
        raise ValueError("default_queue_id must be a non-empty string")

    if requested_queue_id is None:
        return normalized_default

    normalized_requested = requested_queue_id.strip()
    if not normalized_requested:
        raise ValueError("queue_id must be a non-empty string")

    return normalized_requested
