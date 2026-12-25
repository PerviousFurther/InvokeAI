"""Frame-at-a-time Spandrel upscaling with the source soundtrack."""

import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from invokeai.app.invocations.baseinvocation import BaseInvocation, invocation
from invokeai.app.invocations.fields import InputField, MetadataField, VideoField, WithBoard, WithMetadata
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.invocations.primitives import VideoOutput
from invokeai.app.invocations.spandrel_image_to_image import SpandrelImageToImageInvocation
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.app.util.video_encoding import CRF, make_mp4_writer
from invokeai.app.util.video_ingest import probe_media_streams
from invokeai.app.util.video_thumbnails import MAX_VIDEO_FRAME_PIXELS, iter_video_frames, probe_video
from invokeai.backend.model_manager.taxonomy import ModelType
from invokeai.backend.spandrel_image_to_image_model import SpandrelImageToImageModel


@invocation(
    "spandrel_video_upscale",
    title="Upscale Video",
    tags=["video", "upscale", "spandrel"],
    category="upscale",
    version="1.0.0",
    use_cache=False,
)
class SpandrelVideoUpscaleInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Upscale a clip frame by frame and copy its audio without re-encoding."""

    video: VideoField = InputField(description="Source video")
    spandrel_model: ModelIdentifierField = InputField(
        title="Upscaler", ui_model_type=ModelType.SpandrelImageToImage, description="A Spandrel upscaling model."
    )
    scale: float = InputField(default=2, gt=1, le=4, description="Target enlargement factor.")
    tile_size: int = InputField(default=512, ge=64, le=1024, description="Smaller tiles require less VRAM.")
    crf: int = InputField(default=CRF, ge=1, le=51, description="H.264 quality. Lower values retain more detail.")

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> VideoOutput:
        path = context.videos.get_path(self.video.video_name)
        dto = context.videos.get_dto(self.video.video_name)
        if not dto.fps or dto.fps <= 0:
            raise ValueError("Cannot upscale a video with an unknown frame rate.")
        fps = dto.fps
        estimate = max(1, round(dto.duration * fps))
        audio = path if probe_media_streams(path).has_audio else None
        canceled = context.util.is_canceled
        if canceled():
            raise CanceledException
        with tempfile.TemporaryDirectory(prefix="invokeai_upscale_") as folder:
            output = Path(folder) / "upscaled.mp4"
            count = 0
            with (
                context.models.load(self.spandrel_model) as model,
                closing(iter_video_frames(path, is_canceled=canceled)) as frames,
                closing(make_mp4_writer(output, fps, audio_path=audio, audio_codec="copy", crf=self.crf)) as writer,
            ):
                if not isinstance(model, SpandrelImageToImageModel) or model.scale < 2:
                    raise ValueError("Choose a Spandrel model with at least 2x native scale.")
                # Use decoded geometry: a phone video may be rotated relative to its stored dimensions.
                for count, frame in enumerate(frames, start=1):
                    image = Image.fromarray(frame)
                    target = tuple(max(2, 2 * int(n * self.scale / 2 + 0.5)) for n in image.size)
                    if count == 1:
                        width, height = target
                    elif target != (width, height):
                        raise ValueError("Input video dimensions changed during upscaling.")
                    context.util.signal_progress(f"Upscaling frame {count}", percentage=min(1, (count - 1) / estimate))
                    factor = 1
                    while factor < self.scale:
                        if image.width * image.height * model.scale**2 > MAX_VIDEO_FRAME_PIXELS:
                            raise ValueError(
                                "Upscaled frame exceeds the video pixel limit. Choose a smaller model scale."
                            )
                        image = SpandrelImageToImageInvocation.upscale_image(
                            image, self.tile_size, model, canceled, None
                        )
                        factor *= model.scale
                    if canceled():
                        raise CanceledException
                    if image.size != target:
                        image = image.resize((width, height), Image.Resampling.LANCZOS)
                    writer.append_data(np.asarray(image))
                    del image
            if count == 0:
                raise ValueError("Source video has no decodable frames.")
            if canceled():
                raise CanceledException
            # imageio can close successfully after ffmpeg has failed on a short clip.
            out_width, out_height, _, _ = probe_video(output)
            if (out_width, out_height) != (width, height) or (audio and not probe_media_streams(output).has_audio):
                raise ValueError("Encoded video does not match the requested dimensions or soundtrack.")
            if canceled():
                raise CanceledException
            metadata = MetadataField(
                root={
                    **(self.metadata.root if self.metadata else {}),
                    "video_upscale_model": self.spandrel_model.model_dump(mode="json"),
                    "video_upscale_scale": self.scale,
                }
            )
            saved = context.videos.save(
                source_path=output, width=width, height=height, duration=count / fps, fps=fps, metadata=metadata
            )
            return VideoOutput.build(saved, num_frames=count)
