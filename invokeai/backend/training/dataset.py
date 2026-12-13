from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from invokeai.backend.training.contracts import LoRADatasetItem, LoRADatasetSpec

MAX_TRAINING_IMAGES = 1024
MAX_CAPTION_BYTES = 16384
SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def format_caption(caption: str, trigger_word: str | None = None, default_caption: str = "") -> str:
    """Normalize a training caption and prepend `trigger_word` if not already prefixed."""
    base_caption = caption.strip() or default_caption.strip()
    trigger = trigger_word.strip() if trigger_word else ""

    if not trigger:
        return base_caption
    if not base_caption:
        return trigger

    lower_caption = base_caption.lower()
    lower_trigger = trigger.lower()
    if lower_caption == lower_trigger:
        return base_caption
    if lower_caption.startswith(lower_trigger):
        next_char = lower_caption[len(lower_trigger)]
        if next_char == "," or next_char.isspace():
            return base_caption

    return f"{trigger}, {base_caption}"


def load_directory_dataset(
    directory: Path,
    *,
    trigger_word: str | None = None,
    default_caption: str = "",
    repeats: int = 1,
) -> list[LoRADatasetItem]:
    """Load training images and optional sibling `.txt` captions from a directory."""
    if not directory.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {directory}")

    image_paths: list[Path] = []
    for path in directory.iterdir():
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS or not path.is_file():
            continue
        if path.is_symlink():
            raise ValueError("Training images cannot be symbolic links")
        if len(image_paths) >= MAX_TRAINING_IMAGES:
            raise ValueError(f"Training accepts up to {MAX_TRAINING_IMAGES} images")
        image_paths.append(path)
    image_paths.sort(key=lambda path: path.name)
    if not image_paths:
        raise ValueError(f"No supported image files found in directory: {directory}")

    items: list[LoRADatasetItem] = []
    for image_path in image_paths:
        caption_path = image_path.with_suffix(".txt")
        raw_caption = ""
        if caption_path.is_symlink():
            raise ValueError("Training captions cannot be symbolic links")
        if caption_path.is_file():
            with caption_path.open("rb") as stream:
                contents = stream.read(MAX_CAPTION_BYTES + 1)
            if len(contents) > MAX_CAPTION_BYTES:
                raise ValueError("Training caption file exceeds 16 KiB")
            raw_caption = contents.decode("utf-8-sig")
        formatted_caption = format_caption(raw_caption, trigger_word=trigger_word, default_caption=default_caption)
        items.append(LoRADatasetItem(image_path=image_path, caption=formatted_caption, repeats=repeats))

    return items


def resolve_dataset_items(
    spec: LoRADatasetSpec,
    *,
    board_loader: Callable[[str], list[LoRADatasetItem]] | None = None,
) -> list[LoRADatasetItem]:
    """Resolve a `LoRADatasetSpec` into concrete `LoRADatasetItem` records.

    For `source_type="board"`, each loaded item's `repeats` is multiplied by `spec.repeats`.
    For `source_type="items"`, each item retains its own `repeats` (`spec.repeats` is validated to be 1).
    """
    if spec.source_type == "directory":
        assert spec.directory is not None
        return load_directory_dataset(
            spec.directory,
            trigger_word=spec.trigger_word,
            default_caption=spec.default_caption,
            repeats=spec.repeats,
        )

    if spec.source_type == "board":
        assert spec.board_id is not None
        if board_loader is None:
            raise ValueError("board_loader is required when dataset source_type is 'board'")
        loaded_items = board_loader(spec.board_id)
        if not loaded_items:
            raise ValueError(f"Board '{spec.board_id}' contains no training images")
        return [
            LoRADatasetItem(
                image_path=item.image_path,
                caption=format_caption(
                    item.caption,
                    trigger_word=spec.trigger_word,
                    default_caption=spec.default_caption,
                ),
                repeats=item.repeats * spec.repeats,
            )
            for item in loaded_items
        ]

    return [
        LoRADatasetItem(
            image_path=item.image_path,
            caption=format_caption(
                item.caption,
                trigger_word=spec.trigger_word,
                default_caption=spec.default_caption,
            ),
            repeats=item.repeats,
        )
        for item in spec.items
    ]
