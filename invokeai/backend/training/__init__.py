from pathlib import Path

from invokeai.backend.training.contracts import (
    LoRADatasetItem,
    LoRADatasetSpec,
    LoRAHyperparameters,
    LoRATrainingProgress,
    LoRATrainingRequest,
    LoRATrainingResult,
)
from invokeai.backend.training.dataset import (
    SUPPORTED_IMAGE_EXTENSIONS,
    format_caption,
    load_directory_dataset,
    resolve_dataset_items,
)
from invokeai.backend.training.trainer import (
    BaseLoRATrainer,
    LoRATrainerRegistry,
    LoRATrainingCallbacks,
    LoRATrainingCanceledError,
    TrainerFactory,
    resolve_training_queue_id,
)


def create_trainer_registry(model_path: Path) -> LoRATrainerRegistry:
    """Bind the installed base model to a job-local trainer factory."""
    from invokeai.backend.training.sdxl import SDXLLoRATrainer

    registry = LoRATrainerRegistry()
    registry.register(lambda: SDXLLoRATrainer(model_path), base_models=SDXLLoRATrainer.supported_base_models)
    return registry


__all__ = [
    "create_trainer_registry",
    "BaseLoRATrainer",
    "LoRADatasetItem",
    "LoRADatasetSpec",
    "LoRAHyperparameters",
    "LoRATrainerRegistry",
    "LoRATrainingCallbacks",
    "LoRATrainingCanceledError",
    "LoRATrainingProgress",
    "LoRATrainingRequest",
    "LoRATrainingResult",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "TrainerFactory",
    "format_caption",
    "load_directory_dataset",
    "resolve_dataset_items",
    "resolve_training_queue_id",
]
