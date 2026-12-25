from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from invokeai.app.invocations.fields import VideoField
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.invocations.video_upscale import SpandrelVideoUpscaleInvocation
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.util.video_audio import run_ffmpeg_process
from invokeai.app.util.video_encoding import make_mp4_writer, write_stereo_wav
from invokeai.app.util.video_thumbnails import iter_video_frames
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.backend.spandrel_image_to_image_model import SpandrelImageToImageModel
from invokeai.backend.util.devices import TorchDevice

pytestmark = pytest.mark.ffmpeg


def _audio(path: Path) -> bytes:
    result = run_ffmpeg_process(
        ["-i", str(path), "-map", "0:a", "-c:a", "copy", "-f", "adts", "pipe:1"],
        timeout=20,
        capture_stdout=True,
    )
    assert result.returncode == 0
    return result.stdout


@pytest.mark.parametrize("soundtrack,cancel", [(True, False), (False, False), (False, True)])
def test_streamed_video_retains_frames_and_audio_or_cancels_before_save(tmp_path, monkeypatch, soundtrack, cancel):
    path = tmp_path / "source.mp4"
    wav = tmp_path / "audio.wav"
    if soundtrack:
        write_stereo_wav(wav, np.zeros((2, 12000)), 48000)
    with closing(make_mp4_writer(path, 12, audio_path=wav if soundtrack else None)) as writer:
        for gray in [20, 100, 200]:
            writer.append_data(np.full((30, 34, 3), gray, dtype=np.uint8))

    ctx = MagicMock()
    ctx.videos.get_path.return_value = path
    ctx.videos.get_dto.return_value = SimpleNamespace(duration=0.25, fps=12)
    model = MagicMock(spec=SpandrelImageToImageModel, scale=2, dtype=torch.float32)
    model.run.side_effect = lambda image: torch.nn.functional.interpolate(image, scale_factor=2)
    ctx.models.load.return_value = nullcontext(model)
    ctx.util.is_canceled.side_effect = lambda: cancel and model.run.call_count > 0
    monkeypatch.setattr(TorchDevice, "choose_torch_device", staticmethod(lambda: torch.device("cpu")))
    result = tmp_path / "saved.mp4"

    def save(source_path, **kwargs):
        source_path.rename(result)
        return SimpleNamespace(video_name=result.name, **kwargs)

    ctx.videos.save.side_effect = save
    node = SpandrelVideoUpscaleInvocation(
        id="upscale",
        video=VideoField(video_name=path.name),
        spandrel_model=ModelIdentifierField(
            name="2x", key="model", hash="hash", type=ModelType.SpandrelImageToImage, base=BaseModelType.Any
        ),
        scale=1.5,
    )
    if cancel:
        with pytest.raises(CanceledException):
            node.invoke(ctx)
        assert not result.exists()
        return
    out = node.invoke(ctx)
    assert (out.width, out.height, out.fps, out.num_frames) == (52, 46, 12, 3)
    assert [frame.mean() for frame in iter_video_frames(result)] == pytest.approx([20, 100, 200], abs=6)
    if soundtrack:
        assert _audio(result) == _audio(path) != b""
