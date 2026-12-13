import csv
import math
from pathlib import Path

import pytest
import torch
from diffusers import UNet2DConditionModel
from PIL import Image
from safetensors.torch import load_file

from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.lora_conversions.lora_families import LoRALoad, recognize_lora
from invokeai.backend.training import (
    LoRADatasetItem,
    LoRADatasetSpec,
    LoRAHyperparameters,
    LoRATrainingCallbacks,
    LoRATrainingRequest,
    create_trainer_registry,
)
from invokeai.backend.util.devices import TorchDevice
from tests.fixtures.tiny_sdxl import save_tiny_sdxl


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))
    model = tmp_path / "model"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        save_tiny_sdxl(model)
    image = tmp_path / "image.png"
    Image.new("RGB", (192, 256), "orange").save(image)
    request = LoRATrainingRequest(
        base_model_key="tiny",
        base_model_type=BaseModelType.StableDiffusionXL,
        output_name="adapter",
        output_dir=tmp_path / "output",
        dataset=LoRADatasetSpec(source_type="items", items=[LoRADatasetItem(image_path=image, caption="a")]),
        hyperparameters=LoRAHyperparameters(
            resolution=256,
            rank=2,
            alpha=3,
            max_train_steps=2,
            gradient_accumulation_steps=2,
            optimizer="adamw",
            save_every_n_steps=1,
            sample_every_n_steps=2,
            sample_prompts=["a"],
        ),
    )
    return create_trainer_registry(model).get(request.base_model_type), request


def test_train_sample_and_recognize_sdxl(job):
    trainer, request = job
    events = []
    with torch.inference_mode():
        result = trainer.train(
            request, request.dataset.items, callbacks=LoRATrainingCallbacks(on_progress=events.append)
        )
    assert not result.canceled
    assert [event.step for event in events] == [1, 2]
    assert [event.epoch for event in events] == [2, 4]
    assert all(math.isfinite(event.loss) for event in events)
    assert events[1].learning_rate == pytest.approx(events[0].learning_rate / 2)
    assert result.sample_image_paths == events[1].sample_image_paths
    with Image.open(result.sample_image_paths[0]) as preview:
        assert preview.size == (256, 256)
        preview.verify()
    weights = load_file(result.output_path)
    assert any(value.count_nonzero() for key, value in weights.items() if key.endswith("lora_up.weight"))
    assert all(torch.isfinite(value).all() for value in weights.values())
    recognition = recognize_lora(weights, {})
    assert recognition is not None
    assert recognition.family.type == ModelType.LoRA
    assert recognition.verdict == BaseModelType.StableDiffusionXL
    patch = recognition.family.convert(
        weights, LoRALoad("adapter", recognition.verdict, ModelFormat.LyCORIS, lambda: {})
    )
    unet = UNet2DConditionModel.from_pretrained(trainer.model_path / "unet", local_files_only=True)
    projection = unet.down_blocks[1].attentions[0].transformer_blocks[0].attn2.to_k
    base = projection.weight.detach().clone()
    prefix = "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k"
    delta = weights[prefix + ".lora_up.weight"] @ weights[prefix + ".lora_down.weight"]
    assert torch.count_nonzero(delta)
    with LayerPatcher.apply_smart_model_patches(
        model=unet, patches=iter([(patch, 1.0)]), prefix="lora_unet_", dtype=torch.float32, force_direct_patching=True
    ):
        torch.testing.assert_close(projection.weight, base + 1.5 * delta)
    assert result.checkpoint_paths == [event.checkpoint_path for event in events]
    assert all(path.is_file() for path in result.checkpoint_paths)
    assert not any(path.is_dir() for path in request.output_dir.iterdir())


def test_cancel_after_update_keeps_only_completed_checkpoint(job):
    trainer, request = job
    events = []
    callbacks = LoRATrainingCallbacks(on_progress=events.append, is_canceled=lambda: bool(events))
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        result = trainer.train(request, request.dataset.items, callbacks=callbacks)
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(previous)
    assert result.canceled and result.final_step == 1
    assert {tensor.dtype for tensor in load_file(events[0].checkpoint_path).values()} == {torch.float32}
    assert result.output_path is None
    log = request.output_dir / "loss.csv"
    assert set(request.output_dir.iterdir()) == {events[0].checkpoint_path, log}
    with log.open(encoding="utf-8") as f:
        assert [(int(row["step"]), float(row["loss"])) for row in csv.DictReader(f)] == result.loss_history


def test_decode_error_leaves_no_cache_or_export(job):
    trainer, request = job
    request.dataset.items[0].image_path.unlink()
    with pytest.raises(FileNotFoundError):
        trainer.train(request, request.dataset.items)
    assert {path.name for path in request.output_dir.iterdir()} == {"loss.csv"}


def test_component_load_failure_restores_default_dtype(job, monkeypatch: pytest.MonkeyPatch):
    trainer, request = job
    previous = torch.get_default_dtype()

    def fail_load(*args, **kwargs):
        torch.set_default_dtype(torch.float16)
        raise OSError("Truncated checkpoint")

    monkeypatch.setattr(UNet2DConditionModel, "from_pretrained", fail_load)
    try:
        torch.set_default_dtype(torch.float64)
        with pytest.raises(OSError, match="Truncated checkpoint"):
            trainer.train(request, request.dataset.items)
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(previous)


def test_cancel_during_final_export_discards_unpublished_weights(job):
    trainer, request = job
    request.hyperparameters = LoRAHyperparameters(resolution=256, rank=2, max_train_steps=1, optimizer="adamw")
    callbacks = LoRATrainingCallbacks(is_canceled=lambda: any(request.output_dir.glob("*/*.safetensors")))
    result = trainer.train(request, request.dataset.items, callbacks=callbacks)
    assert result.canceled and result.final_step == 1
    assert {path.name for path in request.output_dir.iterdir()} == {"loss.csv"}
