from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api_app import app
from invokeai.app.invocations.lora_training import LoRATrainInvocation
from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.invocation_services import InvocationServices
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.lora_training import training_dataset
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.users.users_common import UserCreateRequest, UserUpdateRequest
from invokeai.backend.model_manager.configs.main import Main_Diffusers_SDXL_Config
from invokeai.backend.training import LoRADatasetSpec, LoRATrainingProgress, LoRATrainingResult

TRAIN = "/api/v1/queue/lora_training"
OPTIONS = {
    "base_model_key": "sdxl",
    "output_name": "style",
    "dataset": {"source_type": "directory", "directory": "pets", "trigger_word": "cat"},
}


@pytest.fixture
def client(mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    services = mock_invoker.services
    services.configuration.lora_training_dir = tmp_path
    services.configuration.lora_training_queue_id = "training"
    services.session_queue = SessionQueue(services.database)
    services.session_queue.start(mock_invoker)
    monkeypatch.setattr(ApiDependencies, "invoker", mock_invoker, raising=False)
    images = tmp_path / "datasets" / "pets"
    images.mkdir(parents=True)
    Image.new("RGB", (16, 16)).save(images / "a.png")
    (images / "a.txt").write_text("kitten", encoding="utf-8")
    return TestClient(app)


@pytest.mark.parametrize(("queue", "resolved"), [(None, "training"), (" default ", "default")])
def test_queue_receipt_replays_one_training_job(client, mock_services: InvocationServices, queue, resolved):
    payload = {**OPTIONS, "queue_id": queue, "idempotency_key": "training-1"}
    first = client.post(TRAIN, json=payload)
    assert first.status_code == 200, first.text
    assert first.json()["queue_id"] == resolved
    assert client.post(TRAIN, json=payload).json()["item_ids"] == first.json()["item_ids"]
    assert client.post(TRAIN, json={**payload, "output_name": "changed"}).status_code == 409
    item = mock_services.session_queue.dequeue()
    assert item is not None
    assert item.queue_id == resolved and item.user_id == "system"
    node = item.session.next()
    assert isinstance(node, LoRATrainInvocation)
    event = mock_services.events.emit_invocation_progress(item, node, "step", 0.5)
    assert event.model_dump(mode="json")["invocation"]["options"] is None
    assert node.options is not None and node.options.output_name == "style"
    assert mock_services.session_queue.dequeue() is None


def test_preview_is_confined_and_uses_raw_captions(client, tmp_path: Path):
    url = f"{TRAIN}/dataset"
    preview = client.post(url, json=OPTIONS["dataset"]).json()
    assert preview["default_queue_id"] == "training"
    assert preview["samples"] == [{"name": "a.png", "caption": "kitten"}]
    for directory in ("../datasets/pets", str(tmp_path / "datasets/pets")):
        assert client.post(url, json={"source_type": "directory", "directory": directory}).status_code == 400
    items = {"source_type": "items", "items": [{"image_path": "../outside.png"}]}
    assert client.post(url, json=items).status_code == 400
    assert client.post(TRAIN, json={**OPTIONS, "output_name": "../unsafe"}).status_code == 422
    assert client.post(TRAIN, json={**OPTIONS, "output_dir": str(tmp_path)}).status_code == 422
    sidecar = tmp_path / "datasets/pets/a.txt"
    sidecar.write_bytes(b"A" * 16385)
    assert client.post(url, json=OPTIONS["dataset"]).status_code == 400


def test_preview_refuses_caption_symlink(client, tmp_path: Path):
    sidecar = tmp_path / "datasets/pets/a.txt"
    secret = tmp_path / "outside.txt"
    sidecar.rename(secret)
    try:
        sidecar.symlink_to(secret)
    except OSError:
        pytest.skip("Symlinks not available")
    response = client.post(f"{TRAIN}/dataset", json=OPTIONS["dataset"])
    assert response.status_code == 400
    assert "kitten" not in response.text


def test_board_metadata_location_and_caption_edits(client, mock_services: InvocationServices, tmp_path: Path):
    mock_services.image_files = DiskImageFileStorage(tmp_path / "gallery")
    board = mock_services.board_records.save("Samples", user_id="system")
    for name in ("pet.png", "other.png", "intermediate.png"):
        mock_services.image_records.save(
            image_name=name,
            image_origin=ResourceOrigin.INTERNAL,
            image_category=ImageCategory.GENERAL,
            width=64,
            height=64,
            has_workflow=False,
            is_intermediate=name == "intermediate.png",
            metadata='{"positive_prompt":"dog"}',
            image_subfolder="pets",
            user_id="system",
        )
        if name != "other.png":
            mock_services.board_image_records.add_image_to_board(board.board_id, name)
    spec = LoRADatasetSpec(source_type="board", board_id=board.board_id, trigger_word="art", repeats=2)
    preview = client.post(f"{TRAIN}/dataset", json=spec.model_dump()).json()
    assert preview["samples"] == [{"name": "pet.png", "caption": "dog"}]
    (item,) = training_dataset(mock_services, "system", spec, {"pet.png": "sleeping"}, preview["fingerprint"])
    assert item.image_path == tmp_path / "gallery/pets/pet.png"
    assert item.caption == "art, sleeping"
    assert item.repeats == 2
    payload = {**OPTIONS, "dataset": spec.model_dump(), "dataset_fingerprint": preview["fingerprint"]}
    assert client.post(TRAIN, json=payload).status_code == 200
    mock_services.board_image_records.add_image_to_board(board.board_id, "other.png")
    ctx = MagicMock()
    ctx._services = mock_services
    ctx._data.queue_item = mock_services.session_queue.dequeue()
    ctx.util.is_canceled.return_value = False
    with pytest.raises(ValueError, match="dataset changed"):
        ctx._data.queue_item.session.next().invoke(ctx)


def test_generic_graph_cannot_bypass_admin_check(client, mock_services: InvocationServices):
    mock_services.configuration.multiuser = True
    user = mock_services.users.create(UserCreateRequest(email="user@example.com", password="abc-XYZ123456!"))
    assert client.post(TRAIN, json=OPTIONS).status_code == 401
    assert client.post(f"{TRAIN}/dataset", json=OPTIONS["dataset"]).status_code == 401
    ctx = MagicMock()
    ctx._services = mock_services
    ctx._data.queue_item.user_id = user.user_id
    ctx.util.is_canceled.return_value = False
    node = LoRATrainInvocation.model_validate({"id": "test", "options": OPTIONS, "use_cache": True})
    assert not node.use_cache
    with pytest.raises(PermissionError):
        node.invoke_internal(ctx, mock_services)


@pytest.mark.parametrize("cancel", [True, False])
def test_training_progress_and_install_only_after_completion(client, mock_services, monkeypatch, tmp_path, cancel):
    model = Main_Diffusers_SDXL_Config.model_construct(key="sdxl", name="SDXL", file_size=4096)
    ctx = MagicMock()
    ctx._services = mock_services
    ctx._data.queue_item = SimpleNamespace(user_id="system", queue_id="training")
    ctx.models.get_config.return_value = model
    ctx.models.get_absolute_path.return_value = tmp_path / "sdxl"
    ctx.util.is_canceled.side_effect = lambda: cancel and ctx.util.signal_progress.called
    mock_services.model_manager = MagicMock()
    install = mock_services.model_manager.install.register_path
    install.return_value = "installed"

    def train(self, request, items, *, callbacks):
        assert request.output_dir.parent == tmp_path
        assert request.queue_id == "training"
        assert items[0].caption == "cat, kitten"
        request.output_dir.mkdir()
        preview = request.output_dir / "preview.png"
        Image.new("RGB", (640, 640)).save(preview)
        callbacks.report_progress(
            LoRATrainingProgress(step=1, total_steps=1, loss=0.25, learning_rate=0.001, sample_image_paths=[preview])
        )
        if callbacks.check_canceled():
            return LoRATrainingResult(base_model_type=model.base, final_step=1, canceled=True)
        path = request.output_dir / "style.safetensors"
        path.touch()
        return LoRATrainingResult(base_model_type=model.base, final_step=1, output_path=path)

    monkeypatch.setattr("invokeai.backend.training.sdxl.SDXLLoRATrainer.train", train)
    node = LoRATrainInvocation.model_validate({"id": "test", "options": OPTIONS})
    if cancel:
        with pytest.raises(CanceledException):
            node.invoke(ctx)
        install.assert_not_called()
        return
    result = node.invoke(ctx)
    assert result.model_key == "installed"
    assert install.call_args.args[0] == tmp_path / result.output_path
    assert install.call_args.kwargs["config"].trigger_phrases == {"cat"}
    message, ratio, image, size = ctx.util.signal_progress.call_args.args
    assert (message, ratio, image.size, size) == ("LoRA step 1/1 loss 0.25", 1, (512, 512), (640, 640))


@pytest.mark.parametrize("phase", ["poll", "preview", "finish"])
def test_admin_revocation_stops_training_before_preview_or_install(
    client, mock_services: InvocationServices, monkeypatch, tmp_path: Path, phase
):
    mock_services.configuration.multiuser = True
    mock_services.users.create(UserCreateRequest(email="other@example.com", password="abc-XYZ123456!", is_admin=True))
    user = mock_services.users.create(
        UserCreateRequest(email="admin@example.com", password="abc-XYZ123456!", is_admin=True)
    )
    mock_services.model_manager = MagicMock()
    ctx = MagicMock()
    ctx._services = mock_services
    ctx._data.queue_item = SimpleNamespace(user_id=user.user_id, queue_id="training")
    ctx.models.get_config.return_value = Main_Diffusers_SDXL_Config.model_construct(
        key="sdxl", name="SDXL", file_size=4096
    )
    ctx.models.get_absolute_path.return_value = tmp_path / "sdxl"
    ctx.util.is_canceled.return_value = False
    now = 0.0
    monkeypatch.setattr("invokeai.app.invocations.lora_training.monotonic", lambda: now)

    def train(self, request, items, *, callbacks):
        nonlocal now
        mock_services.users.update(user.user_id, UserUpdateRequest(is_admin=False))
        if phase == "poll":
            now += 3
            callbacks.check_canceled()
            pytest.fail("A demoted user was allowed to continue training")
        if phase == "preview":
            callbacks.report_progress(
                LoRATrainingProgress(
                    step=1, total_steps=2, loss=0.25, learning_rate=0.001, sample_image_paths=[tmp_path / "private.png"]
                )
            )
        return LoRATrainingResult(
            base_model_type=request.base_model_type, final_step=1, output_path=tmp_path / "trained.safetensors"
        )

    monkeypatch.setattr("invokeai.backend.training.sdxl.SDXLLoRATrainer.train", train)
    node = LoRATrainInvocation.model_validate({"id": "test", "options": OPTIONS})
    with pytest.raises(PermissionError, match="administrator"):
        node.invoke(ctx)
    ctx.util.signal_progress.assert_not_called()
    mock_services.model_manager.install.register_path.assert_not_called()
