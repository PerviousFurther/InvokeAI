from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from invokeai.app.invocations.baseinvocation import BaseInvocation, BaseInvocationOutput, invocation, invocation_output
from invokeai.app.invocations.fields import BoundingBoxField, ImageField, InputField, OutputField, TensorField
from invokeai.app.invocations.primitives import BoundingBoxCollectionOutput, ImageOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.image_util.yolo_detector import detect_regions, load_detector


@invocation("yolo_detect", title="ADetailer YOLO Detection", category="segmentation", version="1.0.0")
class YoloDetectInvocation(BaseInvocation):
    """Detect faces or hands using the single-class YOLOv8n ONNX models."""

    image: ImageField = InputField()
    model: Literal["face", "hand"] = InputField(default="face")
    confidence: float = InputField(default=0.3, ge=0, le=1)
    max_detections: int = InputField(default=2, ge=1, le=32)
    min_area_ratio: float = InputField(default=0.001, ge=0, le=1)

    def invoke(self, context: InvocationContext) -> BoundingBoxCollectionOutput:
        image = context.images.get_pil(self.image.image_name, mode="RGB")
        source = (
            "https://huggingface.co/AbrahamPJ/nightmare-adetailer/resolve/eb37ca29867da6931ffd2caaa7f20d6c1c5ace21/"
        )
        with context.models.load_remote_model(source + self.model + "_yolov8n.onnx", load_detector) as session:
            boxes = detect_regions(session, image, self.confidence, self.max_detections, self.min_area_ratio)
        return BoundingBoxCollectionOutput(
            collection=[
                BoundingBoxField(x_min=x1, y_min=y1, x_max=x2, y_max=y2, score=score) for x1, y1, x2, y2, score in boxes
            ]
        )


@invocation("detailer_select_regions", title="Select Detailer Regions", category="segmentation", version="1.0.0")
class DetailerSelectRegionsInvocation(BaseInvocation):
    """Clip and rank detections before passing a bounded set to the segmenter."""

    image: ImageField = InputField()
    boxes: list[BoundingBoxField] = InputField()
    max_detections: int = InputField(default=2, ge=1, le=32)
    min_area_ratio: float = InputField(default=0.001, ge=0, le=1)

    def invoke(self, context: InvocationContext) -> BoundingBoxCollectionOutput:
        w, h = context.images.get_pil(self.image.image_name).size
        ranked = sorted(self.boxes, key=lambda box: box.score or 0, reverse=True)
        targets = []
        for box in ranked:
            x1, y1, x2, y2 = box.tuple()
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
            if x1 < x2 and y1 < y2 and (x2 - x1) * (y2 - y1) >= self.min_area_ratio * w * h:
                targets.append(BoundingBoxField(x_min=x1, y_min=y1, x_max=x2, y_max=y2, score=box.score))
                if len(targets) >= self.max_detections:
                    break
        return BoundingBoxCollectionOutput(collection=targets)


@invocation_output("detailer_crop_output")
class DetailerCropOutput(BaseInvocationOutput):
    found: bool = OutputField(description="Whether the requested target exists")
    image: ImageField = OutputField(description="Crop for the image encoder")
    mask: ImageField = OutputField(description="White protects pixels outside the target")
    bounds: BoundingBoxField = OutputField(description="Original position of the crop")
    seed: int = OutputField(description="Seed for this crop")


@invocation("detailer_prepare_crop", title="Prepare Detailer Crop", category="image", version="1.1.0")
class DetailerPrepareCropInvocation(BaseInvocation):
    """Prepare one selected detection, optionally restricting edits to a segmentation mask."""

    image: ImageField = InputField()
    boxes: list[BoundingBoxField] = InputField()
    segmentation: TensorField | None = InputField(default=None)
    index: int = InputField(default=0, ge=0, lt=32)
    padding_px: int = InputField(default=32, ge=0, le=512)
    resolution: int = InputField(default=768, ge=256, le=1536, multiple_of=64)
    seed: int = InputField(default=0, ge=0)
    pass_index: int = InputField(default=0, ge=0, le=2)
    mask_dilate: int = InputField(
        default=2, ge=0, le=64, description="Pixels to grow the edit area by, at the crop resolution"
    )

    def invoke(self, context: InvocationContext) -> DetailerCropOutput:
        image = context.images.get_pil(self.image.image_name)
        w, h = image.size
        seed = (self.seed + 100 * self.pass_index + self.index) % (2**32)
        if len(self.boxes) <= self.index:
            return DetailerCropOutput(
                found=False,
                image=self.image,
                mask=self.image,
                bounds=BoundingBoxField(x_min=0, y_min=0, x_max=w, y_max=h),
                seed=seed,
            )
        x1, y1, x2, y2 = self.boxes[self.index].tuple()
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError("Detection lies outside the source image")
        side = max(x2 - x1, y2 - y1) + 2 * self.padding_px
        left = max(0, min(w - side, (x1 + x2 - side) // 2))
        top = max(0, min(h - side, (y1 + y2 - side) // 2))
        bounds = BoundingBoxField(x_min=left, y_min=top, x_max=min(w, left + side), y_max=min(h, top + side))
        crop = image.crop(bounds.tuple())
        mask = Image.new("L", crop.size, 255)
        if self.segmentation:
            tensor = context.tensors.load(self.segmentation.tensor_name)
            if tuple(tensor.shape) != (1, h, w):
                raise ValueError("Segmentation mask must match the source image")
            inside = Image.fromarray(tensor[0, y1:y2, x1:x2].bool().cpu().numpy()).convert("L")
            mask.paste(ImageOps.invert(inside), (x1 - left, y1 - top))
        else:
            ImageDraw.Draw(mask).rectangle((x1 - left, y1 - top, x2 - left - 1, y2 - top - 1), fill=0)
        size = (self.resolution, self.resolution)
        scaled_mask = mask.resize(size, Image.Resampling.NEAREST)
        if self.mask_dilate:
            # Black marks the edit area, so a min filter grows it.
            scaled_mask = scaled_mask.filter(ImageFilter.MinFilter(2 * self.mask_dilate + 1))
        return DetailerCropOutput(
            found=True,
            seed=seed,
            bounds=bounds,
            image=ImageField(image_name=context.images.save(crop.resize(size, Image.Resampling.LANCZOS)).image_name),
            mask=ImageField(image_name=context.images.save(scaled_mask).image_name),
        )


def match_lab_colors(refined: Image.Image, original: Image.Image, mask: Image.Image) -> Image.Image:
    """Shift `refined` so its LAB mean and spread match `original`'s along the inner edge of the edit area.

    The mask is black where the crop was regenerated. Masked denoising re-imposes the protected context, so drift
    only shows inside the edit area; its band next to the context is where both images should still agree and
    where a cast shows as a seam. The whole edit area is the reference when it touches no context. All three
    images must share a size. Returns `refined` unchanged when nothing was edited.
    """
    edit = np.asarray(mask.convert("L")) < 128
    if not edit.any():
        return refined
    band = max(4, round(min(refined.size) / 16))
    near_context = cv2.dilate((~edit).astype(np.uint8), np.ones((2 * band + 1, 2 * band + 1), np.uint8)) > 0
    reference = edit & near_context
    if not reference.any():
        reference = edit

    def to_lab(img: Image.Image) -> np.ndarray:
        return cv2.cvtColor(np.asarray(img.convert("RGB"), dtype=np.float32) / 255, cv2.COLOR_RGB2LAB)

    lab = to_lab(refined)
    source, target = lab[reference], to_lab(original)[reference]
    source_mean, source_std = source.mean(axis=0), source.std(axis=0)
    target_mean, target_std = target.mean(axis=0), target.std(axis=0)
    # A flat channel carries no spread to match; shift its mean only.
    scale = np.where(source_std > 1e-3, target_std / np.maximum(source_std, 1e-3), 1.0).astype(np.float32)
    lab = (lab - source_mean) * scale + target_mean
    rgb = np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)
    result = Image.fromarray(np.round(rgb * 255).astype(np.uint8), "RGB")
    if "A" in refined.getbands():
        result.putalpha(refined.getchannel("A"))
    return result if result.mode == refined.mode else result.convert(refined.mode)


@invocation("detailer_composite", title="Composite Detailer Crop", category="image", version="1.1.0")
class DetailerCompositeInvocation(BaseInvocation):
    """Blend a refined target back into its original frame."""

    image: ImageField = InputField()
    refined: ImageField = InputField()
    mask: ImageField = InputField()
    bounds: BoundingBoxField = InputField()
    feather: float = InputField(default=8, ge=0, le=128)
    color_match: Literal["none", "lab"] = InputField(
        default="none", description="Match the refined crop's colors to the original along the edit area's edge"
    )

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name).copy()
        x1, y1, x2, y2 = self.bounds.tuple()
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise ValueError("Crop lies outside the original image")
        size = (x2 - x1, y2 - y1)
        refined = context.images.get_pil(self.refined.image_name)
        mask = context.images.get_pil(self.mask.image_name, mode="L")
        if self.color_match == "lab":
            # Compare at the refined crop's resolution, where the mask was drawn.
            original = image.crop((x1, y1, x2, y2)).resize(refined.size, Image.Resampling.LANCZOS)
            refined = match_lab_colors(refined, original, mask.resize(refined.size, Image.Resampling.NEAREST))
        blend = (
            ImageOps.invert(mask).filter(ImageFilter.GaussianBlur(self.feather)).resize(size, Image.Resampling.LANCZOS)
        )
        image.paste(refined.resize(size, Image.Resampling.LANCZOS), (x1, y1), blend)
        return ImageOutput.build(context.images.save(image))
