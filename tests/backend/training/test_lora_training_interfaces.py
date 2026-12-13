from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import ValidationError

from invokeai.app.services.config.config_default import DefaultInvokeAIAppConfig, InvokeAIAppConfig
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.training import (
    BaseLoRATrainer,
    LoRADatasetItem,
    LoRADatasetSpec,
    LoRAHyperparameters,
    LoRATrainerRegistry,
    LoRATrainingCallbacks,
    LoRATrainingCanceledError,
    LoRATrainingProgress,
    LoRATrainingRequest,
    LoRATrainingResult,
    format_caption,
    load_directory_dataset,
    resolve_dataset_items,
    resolve_training_queue_id,
)


class _DummyCPUTrainer(BaseLoRATrainer):
    """Lightweight CPU-only trainer double for verifying progress and cancellation contracts."""

    supported_base_models: ClassVar[frozenset[BaseModelType]] = frozenset({BaseModelType.StableDiffusionXL})

    def __init__(self, *, raise_on_cancel: bool = False) -> None:
        self._raise_on_cancel = raise_on_cancel

    def train(
        self,
        request: LoRATrainingRequest,
        items: list[LoRADatasetItem],
        *,
        callbacks: LoRATrainingCallbacks | None = None,
    ) -> LoRATrainingResult:
        self.validate_request(request)
        if not items:
            raise ValueError("items must not be empty")

        request.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = request.output_dir / f"{request.output_name}.safetensors"
        loss_history: list[tuple[int, float]] = []
        total_steps = request.hyperparameters.max_train_steps

        for step in range(1, total_steps + 1):
            if callbacks is not None and callbacks.check_canceled():
                if self._raise_on_cancel:
                    raise LoRATrainingCanceledError(f"Training canceled before step {step}")
                return LoRATrainingResult(
                    output_path=None,
                    base_model_type=request.base_model_type,
                    final_step=step - 1,
                    loss_history=loss_history,
                    canceled=True,
                )

            loss = round(1.0 / step, 4)
            loss_history.append((step, loss))
            if callbacks is not None:
                callbacks.report_progress(
                    LoRATrainingProgress(
                        step=step,
                        total_steps=total_steps,
                        epoch=1,
                        loss=loss,
                        learning_rate=request.hyperparameters.learning_rate,
                        eta_seconds=float(total_steps - step),
                    )
                )

        output_path.write_bytes(b"dummy-lora")
        return LoRATrainingResult(
            output_path=output_path,
            base_model_type=request.base_model_type,
            final_step=total_steps,
            loss_history=loss_history,
            canceled=False,
        )


def test_config_lora_training_defaults_and_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INVOKEAI_LORA_TRAINING_QUEUE_ID", raising=False)
    monkeypatch.delenv("INVOKEAI_LORA_TRAINING_DIR", raising=False)

    default_cfg = DefaultInvokeAIAppConfig()
    default_cfg._root = tmp_path

    assert default_cfg.lora_training_queue_id == "default"
    assert default_cfg.lora_training_dir == Path("lora_training")
    assert default_cfg.lora_training_path == (tmp_path / "lora_training").resolve()

    custom_cfg = InvokeAIAppConfig(
        lora_training_queue_id="  lora_training  ",
        lora_training_dir=Path("custom/training"),
    )
    custom_cfg._root = tmp_path

    assert custom_cfg.lora_training_queue_id == "lora_training"
    assert custom_cfg.lora_training_path == (tmp_path / "custom/training").resolve()

    with pytest.raises(ValidationError, match="lora_training_queue_id"):
        DefaultInvokeAIAppConfig(lora_training_queue_id="   ")


def test_resolve_training_queue_id() -> None:
    assert resolve_training_queue_id(None) == "default"
    assert resolve_training_queue_id(None, default_queue_id="dedicated-gpu") == "dedicated-gpu"
    assert resolve_training_queue_id("  training_q  ", default_queue_id="default") == "training_q"

    with pytest.raises(ValueError, match="queue_id"):
        resolve_training_queue_id("   ")

    with pytest.raises(ValueError, match="default_queue_id"):
        resolve_training_queue_id(None, default_queue_id="  ")


def test_dataset_spec_validation(tmp_path: Path) -> None:
    dir_spec = LoRADatasetSpec(source_type="directory", directory=tmp_path)
    assert dir_spec.directory == tmp_path

    board_spec = LoRADatasetSpec(source_type="board", board_id="  board-123  ")
    assert board_spec.board_id == "board-123"

    item = LoRADatasetItem(image_path=tmp_path / "img.png", caption="a cat")
    items_spec = LoRADatasetSpec(source_type="items", items=[item])
    assert len(items_spec.items) == 1

    with pytest.raises(ValidationError):
        LoRADatasetSpec(source_type="directory")

    with pytest.raises(ValidationError):
        LoRADatasetSpec(source_type="board", board_id="   ")

    with pytest.raises(ValidationError):
        LoRADatasetSpec(source_type="items", items=[])

    with pytest.raises(ValidationError):
        LoRADatasetSpec(source_type="directory", directory=tmp_path, board_id="board-1")

    with pytest.raises(ValidationError, match="repeats must be 1"):
        LoRADatasetSpec(source_type="items", items=[item], repeats=2)


def test_training_output_limits_include_each_prompt_and_fallback() -> None:
    LoRAHyperparameters(max_train_steps=1009, save_every_n_steps=10, sample_every_n_steps=10, sample_prompts=["a"] * 10)
    with pytest.raises(ValidationError, match="100 periodic checkpoints"):
        LoRAHyperparameters(max_train_steps=1010, save_every_n_steps=10)
    with pytest.raises(ValidationError, match="1000 previews"):
        LoRAHyperparameters(max_train_steps=1001, sample_every_n_steps=1)
    with pytest.raises(ValidationError, match="1000 previews"):
        LoRAHyperparameters(max_train_steps=501, sample_every_n_steps=1, sample_prompts=["a", "b"])
    with pytest.raises(ValidationError, match="sample_prompts"):
        LoRAHyperparameters(sample_prompts=["a"] * 17)
    with pytest.raises(ValidationError, match="sample_prompts"):
        LoRAHyperparameters(sample_prompts=["a" * 2049])


def test_hyperparameters_request_and_result_validation(tmp_path: Path) -> None:
    hp = LoRAHyperparameters(resolution=768, rank=32, alpha=32.0, max_train_steps=10)
    assert hp.resolution == 768

    with pytest.raises(ValidationError, match="multiple of 64"):
        LoRAHyperparameters(resolution=700)

    valid_spec = LoRADatasetSpec(source_type="directory", directory=tmp_path)
    req = LoRATrainingRequest(
        base_model_key="  sdxl-base  ",
        base_model_type=BaseModelType.StableDiffusionXL,
        output_name="my_style_lora",
        output_dir=tmp_path / "out",
        dataset=valid_spec,
        hyperparameters=hp,
        queue_id="  training-queue  ",
    )
    assert req.base_model_key == "sdxl-base"
    assert req.output_name == "my_style_lora"
    assert req.queue_id == "training-queue"
    assert req.auto_install is True

    with pytest.raises(ValidationError, match="base_model_key"):
        LoRATrainingRequest(
            base_model_key="   ",
            base_model_type=BaseModelType.StableDiffusionXL,
            output_name="valid_name",
            output_dir=tmp_path / "out",
            dataset=valid_spec,
        )

    with pytest.raises(ValidationError, match="queue_id"):
        LoRATrainingRequest(
            base_model_key="sdxl-base",
            base_model_type=BaseModelType.StableDiffusionXL,
            output_name="valid_name",
            output_dir=tmp_path / "out",
            dataset=valid_spec,
            queue_id="   ",
        )

    for bad_name in (
        ".",
        "..",
        "../escape",
        "nested/name",
        r"nested\name",
        "   ",
        "a..b",
        "C:evil",
        "bad*name",
        "bad?name",
        'bad"name',
        "bad<name>",
        "bad|name",
        "null\x00byte",
        "ctrl\x1fchar",
        "trailing.",
        "trailing ",
        " leading",
    ):
        with pytest.raises(ValidationError):
            LoRATrainingRequest(
                base_model_key="sdxl-base",
                base_model_type=BaseModelType.StableDiffusionXL,
                output_name=bad_name,
                output_dir=tmp_path / "out",
                dataset=valid_spec,
            )

    canceled_without_output = LoRATrainingResult(
        output_path=None,
        base_model_type=BaseModelType.StableDiffusionXL,
        final_step=0,
        canceled=True,
    )
    assert canceled_without_output.output_path is None

    with pytest.raises(ValidationError, match="output_path is required"):
        LoRATrainingResult(
            output_path=None,
            base_model_type=BaseModelType.StableDiffusionXL,
            final_step=5,
            canceled=False,
        )


def test_format_caption_trigger_word_handling() -> None:
    assert format_caption("a red fox", trigger_word="sks") == "sks, a red fox"
    assert format_caption("sks, a red fox", trigger_word="sks") == "sks, a red fox"
    assert format_caption("SKS a red fox", trigger_word="sks") == "SKS a red fox"
    assert format_caption("sks", trigger_word="sks") == "sks"
    assert format_caption("sksfoo portrait", trigger_word="sks") == "sks, sksfoo portrait"
    assert format_caption("", trigger_word="sks", default_caption="portrait") == "sks, portrait"
    assert format_caption("   ", trigger_word="sks", default_caption="") == "sks"
    assert format_caption("  ", trigger_word=None, default_caption="fallback") == "fallback"

    # Unicode case-folding where `.lower()` expands string length ("İ" -> "i\u0307")
    assert format_caption("İa", trigger_word="i\u0307") == "i\u0307, İa"
    assert format_caption("İ a fox", trigger_word="i\u0307") == "İ a fox"


def test_load_directory_dataset_and_resolve_items(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()

    (dataset_dir / "02_photo.jpg").write_bytes(b"jpg")
    (dataset_dir / "02_photo.txt").write_bytes("\ufeffohwx, sitting in a park\n".encode("utf-8"))
    (dataset_dir / "01_portrait.png").write_bytes(b"png")
    (dataset_dir / "03_sketch.WEBP").write_bytes(b"webp")
    (dataset_dir / "03_sketch.txt").write_text("ink drawing of a mountain", encoding="utf-8")
    (dataset_dir / "notes.json").write_text("{}", encoding="utf-8")

    items = load_directory_dataset(
        dataset_dir,
        trigger_word="ohwx",
        default_caption="studio portrait",
        repeats=3,
    )
    assert [item.image_path.name for item in items] == ["01_portrait.png", "02_photo.jpg", "03_sketch.WEBP"]
    assert [item.caption for item in items] == [
        "ohwx, studio portrait",
        "ohwx, sitting in a park",
        "ohwx, ink drawing of a mountain",
    ]
    assert all(item.repeats == 3 for item in items)

    resolved_dir = resolve_dataset_items(
        LoRADatasetSpec(
            source_type="directory",
            directory=dataset_dir,
            trigger_word="ohwx",
            default_caption="studio portrait",
            repeats=2,
        )
    )
    assert [item.image_path.name for item in resolved_dir] == ["01_portrait.png", "02_photo.jpg", "03_sketch.WEBP"]
    assert all(item.repeats == 2 for item in resolved_dir)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No supported image files"):
        load_directory_dataset(empty_dir)

    with pytest.raises(FileNotFoundError):
        load_directory_dataset(tmp_path / "does_not_exist")

    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("hi", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        load_directory_dataset(not_a_dir)

    board_spec = LoRADatasetSpec(
        source_type="board",
        board_id="board-42",
        trigger_word="ohwx",
        default_caption="default subject",
        repeats=3,
    )
    with pytest.raises(ValueError, match="board_loader is required"):
        resolve_dataset_items(board_spec)

    with pytest.raises(ValueError, match="contains no training images"):
        resolve_dataset_items(board_spec, board_loader=lambda _board_id: [])

    board_items = resolve_dataset_items(
        board_spec,
        board_loader=lambda board_id: [
            LoRADatasetItem(image_path=tmp_path / f"{board_id}.png", caption="", repeats=2),
            LoRADatasetItem(image_path=tmp_path / f"{board_id}_2.png", caption="standing", repeats=1),
        ],
    )
    assert [item.caption for item in board_items] == ["ohwx, default subject", "ohwx, standing"]
    assert [item.repeats for item in board_items] == [6, 3]

    explicit_spec = LoRADatasetSpec(
        source_type="items",
        items=[LoRADatasetItem(image_path=dataset_dir / "01_portrait.png", caption="close-up", repeats=4)],
        trigger_word="ohwx",
    )
    resolved_explicit = resolve_dataset_items(explicit_spec)
    assert len(resolved_explicit) == 1
    assert resolved_explicit[0].caption == "ohwx, close-up"
    assert resolved_explicit[0].repeats == 4


def test_trainer_registry_and_dummy_training_lifecycle(tmp_path: Path) -> None:
    registry = LoRATrainerRegistry()
    registry.register(_DummyCPUTrainer)

    assert registry.supported_models() == frozenset({BaseModelType.StableDiffusionXL})
    trainer = registry.get(BaseModelType.StableDiffusionXL)
    assert isinstance(trainer, _DummyCPUTrainer)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(_DummyCPUTrainer)

    with pytest.raises(KeyError, match="No LoRA trainer registered"):
        registry.get(BaseModelType.Flux)

    dataset_item = LoRADatasetItem(image_path=tmp_path / "sample.png", caption="ohwx, test")
    request = LoRATrainingRequest(
        base_model_key="sdxl-base",
        base_model_type=BaseModelType.StableDiffusionXL,
        output_name="dummy_lora",
        output_dir=tmp_path / "output",
        dataset=LoRADatasetSpec(source_type="items", items=[dataset_item]),
        hyperparameters=LoRAHyperparameters(max_train_steps=4),
    )

    progress_events: list[LoRATrainingProgress] = []
    result = trainer.train(
        request,
        [dataset_item],
        callbacks=LoRATrainingCallbacks(on_progress=progress_events.append),
    )

    assert result.canceled is False
    assert result.final_step == 4
    assert result.output_path is not None and result.output_path.is_file()
    assert len(progress_events) == 4
    assert [event.step for event in progress_events] == [1, 2, 3, 4]
    assert result.loss_history == [(1, 1.0), (2, 0.5), (3, 0.3333), (4, 0.25)]

    # Cooperative cancellation returning canceled=True and output_path=None
    steps_seen = 0

    def cancel_after_two() -> bool:
        return steps_seen >= 2

    def track_progress(progress: LoRATrainingProgress) -> None:
        nonlocal steps_seen
        steps_seen = progress.step

    canceled_result = trainer.train(
        request,
        [dataset_item],
        callbacks=LoRATrainingCallbacks(on_progress=track_progress, is_canceled=cancel_after_two),
    )
    assert canceled_result.canceled is True
    assert canceled_result.output_path is None
    assert canceled_result.final_step == 2
    assert len(canceled_result.loss_history) == 2

    # Cooperative cancellation raising LoRATrainingCanceledError
    raising_registry = LoRATrainerRegistry()
    raising_registry.register(
        lambda: _DummyCPUTrainer(raise_on_cancel=True),
        base_models=[BaseModelType.StableDiffusionXL],
    )
    raising_trainer = raising_registry.get(BaseModelType.StableDiffusionXL)
    with pytest.raises(LoRATrainingCanceledError, match="canceled"):
        raising_trainer.train(
            request,
            [dataset_item],
            callbacks=LoRATrainingCallbacks(is_canceled=lambda: True),
        )

    # Unsupported architecture rejected by validate_request
    wrong_arch_request = request.model_copy(update={"base_model_type": BaseModelType.Flux})
    with pytest.raises(ValueError, match="does not support base model type"):
        trainer.validate_request(wrong_arch_request)
