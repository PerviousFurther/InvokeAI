"""Server-owned paths and account checks shared by training and dataset preview."""

import hashlib
import json
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field

from invokeai.app.services.board_access.board_access_common import BoardAction, BoardViewer, queue_viewer
from invokeai.app.services.invocation_services import InvocationServices
from invokeai.app.services.users.users_common import SYSTEM_USER_ID
from invokeai.backend.training import (
    SUPPORTED_IMAGE_EXTENSIONS,
    LoRADatasetItem,
    LoRADatasetSpec,
    LoRAHyperparameters,
    LoRATrainingRequest,
    format_caption,
    resolve_dataset_items,
)
from invokeai.backend.training.dataset import MAX_CAPTION_BYTES, MAX_TRAINING_IMAGES


class LoRATrainingOptions(BaseModel, extra="forbid"):
    base_model_key: Annotated[str, AfterValidator(LoRATrainingRequest.validate_base_model_key)]
    output_name: Annotated[
        str, Field(min_length=1, max_length=128), AfterValidator(LoRATrainingRequest.validate_output_name)
    ]
    dataset: LoRADatasetSpec
    dataset_fingerprint: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    caption_overrides: dict[str, Annotated[str, Field(max_length=MAX_CAPTION_BYTES)]] = Field(
        default_factory=dict, max_length=MAX_TRAINING_IMAGES
    )
    hyperparameters: LoRAHyperparameters = Field(default_factory=LoRAHyperparameters)
    auto_install: bool = True


def require_training_admin(services: InvocationServices, user_id: str) -> BoardViewer:
    # A graph can be queued without using the training API or executed after a role change.
    if services.configuration.multiuser == (user_id == SYSTEM_USER_ID):
        raise PermissionError("Queue user does not match the current authentication mode")
    viewer = queue_viewer(user_id, multiuser=services.configuration.multiuser, users=services.users)
    if viewer is None or not viewer.is_admin:
        raise PermissionError("LoRA training requires an active administrator")
    return viewer


def _local_path(root: Path, relative: Path) -> Path:
    if relative.anchor or ".." in relative.parts or ":" in str(relative):
        raise ValueError("Use paths relative to the training datasets folder")
    path = root / relative
    if not path.resolve().is_relative_to(root):
        raise ValueError("Dataset path leaves the training datasets folder")
    return path


def _check_size(count: int) -> None:
    if count > MAX_TRAINING_IMAGES:
        raise ValueError(f"Training accepts up to {MAX_TRAINING_IMAGES} images")


def _local_dataset(root: Path, spec: LoRADatasetSpec) -> list[LoRADatasetItem]:
    if spec.directory is None:
        _check_size(len(spec.items))
        items = []
        for source in spec.items:
            path = _local_path(root, source.image_path)
            if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS or not path.is_file():
                raise ValueError("Expected a supported image in the training datasets folder")
            items.append(source.model_copy(update={"image_path": path}))
        return items

    directory = _local_path(root, spec.directory)
    return resolve_dataset_items(spec.model_copy(update={"directory": directory}))


def dataset_fingerprint(items: list[LoRADatasetItem]) -> str:
    """Bind the preview to the ordered filenames and captions before user edits."""
    digest = hashlib.sha256()
    for item in items:
        digest.update(json.dumps([item.image_path.name, item.caption], ensure_ascii=False).encode("utf-8"))
    return digest.hexdigest()


def training_dataset(
    services: InvocationServices,
    user_id: str,
    spec: LoRADatasetSpec,
    overrides: dict[str, str] | None = None,
    expected_fingerprint: str | None = None,
) -> list[LoRADatasetItem]:
    viewer = require_training_admin(services, user_id)

    def board_loader(board_id: str) -> list[LoRADatasetItem]:
        services.board_access.require(board_id, viewer.user_id, viewer.is_admin, BoardAction.Read)
        rows = services.database.queries.images.board_training_images(board_id, MAX_TRAINING_IMAGES + 1)
        _check_size(len(rows))
        items = []
        for name, folder, metadata in rows:
            path = services.image_files.get_path(name, image_subfolder=folder)
            data = json.loads(metadata) if metadata else {}
            caption = data.get("positive_prompt") if isinstance(data, dict) else None
            items.append(LoRADatasetItem(image_path=path, caption=caption if isinstance(caption, str) else ""))
        return items

    raw = spec.model_copy(update={"trigger_word": None, "default_caption": ""})
    if raw.source_type == "board":
        items = resolve_dataset_items(raw, board_loader=board_loader)
    else:
        root = (services.configuration.lora_training_path / "datasets").resolve()
        items = _local_dataset(root, raw)
    if expected_fingerprint is not None and dataset_fingerprint(items) != expected_fingerprint:
        raise ValueError("Training dataset changed; refresh the captions")
    if overrides is not None:
        if overrides.keys() - {item.image_path.name for item in items}:
            raise ValueError("Training dataset changed; refresh the captions")
        for item in items:
            caption = overrides.get(item.image_path.name, item.caption)
            item.caption = format_caption(caption, spec.trigger_word, spec.default_caption)
    return items
