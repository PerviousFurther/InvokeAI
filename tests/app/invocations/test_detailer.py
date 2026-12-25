from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image, ImageOps

from invokeai.app.invocations.detailer import (
    DetailerCompositeInvocation,
    DetailerPrepareCropInvocation,
    DetailerSelectRegionsInvocation,
)
from invokeai.app.invocations.fields import BoundingBoxField, ImageField, TensorField
from invokeai.backend.image_util.yolo_detector import detect_regions
from invokeai.backend.layer_diffusion.decoder import decode_rgba
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat
from invokeai.backend.patches.lora_conversions.lora_families import LoRALoad, recognize_lora


def test_letterbox_nms_area_and_ranking():
    predictions = np.zeros((1, 5, 8400), dtype=np.float32)
    predictions[0, :, :4] = np.array(
        [[320, 320, 128, 64, 0.9], [322, 322, 128, 64, 0.7], [1, 1, 1, 1, 0.95], [64, 192, 64, 64, 0.6]]
    ).T
    session = Mock()
    session.run.return_value = [predictions]
    boxes = detect_regions(session, Image.new("RGB", (320, 160)), 0.3, 4, 0.001)
    assert [box[:4] for box in boxes] == [(128, 64, 192, 96), (16, 0, 48, 32)]


def _context(images, tensor=None):
    def save(image):
        name = str(len(images))
        images[name] = image
        return SimpleNamespace(image_name=name, width=image.width, height=image.height)

    return SimpleNamespace(
        images=SimpleNamespace(get_pil=lambda name, mode=None: images[name], save=save),
        tensors=SimpleNamespace(load=lambda name: tensor),
    )


def test_detailer_selects_bounded_targets_and_blends_mask_only():
    images = {"source": Image.new("RGB", (240, 160), "red"), "refined": Image.new("RGB", (256, 256), "blue")}
    ctx = _context(images)
    source = ImageField(image_name="source")
    targets = (
        DetailerSelectRegionsInvocation(
            id="select",
            image=source,
            max_detections=1,
            boxes=[
                BoundingBoxField(x_min=1, y_min=2, x_max=4, y_max=7, score=0.99),
                BoundingBoxField(x_min=0, y_min=0, x_max=10, y_max=10, score=0.4),
                BoundingBoxField(x_min=50, y_min=50, x_max=90, y_max=90, score=0.9),
            ],
        )
        .invoke(ctx)
        .collection
    )
    assert [box.tuple() for box in targets] == [(50, 50, 90, 90)]
    crop = DetailerPrepareCropInvocation(
        id="crop", image=source, boxes=targets, padding_px=20, resolution=256, pass_index=1, seed=12
    )
    missing = crop.model_copy(update={"index": 1}).invoke(ctx)
    assert not missing.found and missing.image == source and len(images) == 2
    selected = crop.invoke(ctx)
    assert selected.seed == 112 and selected.bounds.tuple() == (30, 30, 110, 110)
    result = DetailerCompositeInvocation(
        id="blend", image=source, refined=ImageField(image_name="refined"), mask=selected.mask, bounds=selected.bounds
    ).invoke(ctx)
    final = images[result.image.image_name]
    assert final.getpixel((70, 70)) == (0, 0, 255)
    assert final.getpixel((36, 36)) == images["source"].getpixel((70, 70)) == (255, 0, 0)
    assert 0 < final.getpixel((50, 70))[2] < 255


# A 128 px target padded by 64 px yields a 256 px crop at (128, 128), so the crop is never rescaled at resolution 256.
_TARGET = [BoundingBoxField(x_min=192, y_min=192, x_max=320, y_max=320)]


def _gradient_source():
    red = np.linspace(40, 200, 512).round().astype(np.uint8)
    pixels = np.empty((512, 512, 3), dtype=np.uint8)
    pixels[..., 0], pixels[..., 1], pixels[..., 2] = red, 100, 80
    return Image.fromarray(pixels, "RGB")


def test_detailer_mask_dilate_grows_edit_area_by_radius():
    images = {"source": Image.new("RGB", (512, 512))}
    ctx = _context(images)
    crop = DetailerPrepareCropInvocation(
        id="crop", image=ImageField(image_name="source"), boxes=_TARGET, padding_px=64, resolution=256
    )
    for radius, expected in [(0, (64, 64, 192, 192)), (None, (62, 62, 194, 194)), (5, (59, 59, 197, 197))]:
        invocation = crop if radius is None else crop.model_copy(update={"mask_dilate": radius})
        output = invocation.invoke(ctx)
        assert output.bounds.tuple() == (128, 128, 384, 384)
        mask = images[output.mask.image_name]
        assert set(mask.getdata()) == {0, 255}
        assert ImageOps.invert(mask).getbbox() == expected


def test_detailer_lab_color_match_removes_cast_inside_edit_area():
    source = _gradient_source()
    images = {"source": source}
    ctx = _context(images)
    crop = DetailerPrepareCropInvocation(
        id="crop", image=ImageField(image_name="source"), boxes=_TARGET, padding_px=64, resolution=256
    ).invoke(ctx)
    # Masked denoising keeps the context, so the cast exists only where the mask is black.
    cast = np.array([40, -25, 20])
    edit = np.asarray(images[crop.mask.image_name]) < 128
    refined = np.asarray(source.crop(crop.bounds.tuple()), dtype=np.int16)
    refined[edit] += cast
    images["refined"] = Image.fromarray(refined.astype(np.uint8), "RGB")
    composite = DetailerCompositeInvocation(
        id="blend",
        image=ImageField(image_name="source"),
        refined=ImageField(image_name="refined"),
        mask=crop.mask,
        bounds=crop.bounds,
        feather=0,
    )

    def edit_center(invocation):
        output = images[invocation.invoke(ctx).image.image_name]
        return np.asarray(output, dtype=np.int16)[224:288, 224:288]

    original = np.asarray(source, dtype=np.int16)[224:288, 224:288]
    assert np.array_equal(edit_center(composite) - original, np.broadcast_to(cast, original.shape))
    assert np.abs(edit_center(composite.model_copy(update={"color_match": "lab"})) - original).max() <= 4


def _uniform_composite(mask_value):
    images = {
        "source": Image.new("RGB", (512, 512), (120, 90, 60)),
        "refined": Image.new("RGBA", (256, 256), (160, 65, 80, 255)),
        "mask": Image.new("L", (256, 256), mask_value),
    }
    composite = DetailerCompositeInvocation(
        id="blend",
        image=ImageField(image_name="source"),
        refined=ImageField(image_name="refined"),
        mask=ImageField(image_name="mask"),
        bounds=BoundingBoxField(x_min=128, y_min=128, x_max=384, y_max=384),
        color_match="lab",
    )
    return images[composite.invoke(_context(images)).image.image_name]


def test_detailer_lab_color_match_without_edit_area_keeps_source():
    assert _uniform_composite(255).getpixel((256, 256)) == (120, 90, 60)


def test_detailer_lab_color_match_shifts_flat_edit_area_without_context():
    # No context leaves no edge band, so the whole edit area is the reference; its zero spread allows a shift only.
    output = _uniform_composite(0)
    assert output.mode == "RGB"
    assert np.abs(np.subtract(output.getpixel((256, 256)), (120, 90, 60))).max() <= 1


def test_detailer_rejects_segmentation_of_another_size():
    images = {"source": Image.new("RGB", (512, 512))}
    crop = DetailerPrepareCropInvocation(
        id="crop",
        image=ImageField(image_name="source"),
        boxes=_TARGET,
        segmentation=TensorField(tensor_name="mask"),
    )
    with pytest.raises(ValueError, match="Segmentation mask must match"):
        crop.invoke(_context(images, torch.ones(1, 256, 256, dtype=torch.bool)))


def test_layerdiffuse_attention_probe_and_patch_conversion():
    prefix = "diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight::lora::"
    state = {prefix + "0": torch.empty(640, 256, device="meta"), prefix + "1": torch.empty(256, 2048, device="meta")}
    match = recognize_lora(state, {})
    assert match and match.verdict == BaseModelType.StableDiffusionXL
    patches = match.family.convert(state, LoRALoad("adapter", match.verdict, ModelFormat.LyCORIS, lambda: {}))
    layer = patches.layers["lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k"]
    assert layer.up is state[prefix + "0"] and layer.down is state[prefix + "1"]
    assert recognize_lora({prefix + "1": state[prefix + "1"]}, {}) is None


def test_transparent_decode_tiles_preserve_alignment_and_alpha():
    class Decoder:
        conv_in = torch.nn.Conv2d(3, 3, 1)

        def __call__(self, pixels, latents):
            alpha = torch.nn.functional.interpolate(latents[:, :1], scale_factor=8)
            return torch.cat([alpha, pixels], dim=1)

    latents = torch.zeros(1, 4, 10, 57)
    latents[:, :, 3:5, 47:50] = 1
    image = Image.new("RGB", (456, 80), (50, 100, 150))
    output = decode_rgba(Decoder(), torch.device("cpu"), image, latents, lambda _: None)
    assert output.size == image.size
    assert output.getpixel((375, 24)) == (50, 100, 150, 0)
    assert output.getpixel((376, 24)) == output.getpixel((399, 39)) == (50, 100, 150, 255)
    assert output.getpixel((400, 39)) == (50, 100, 150, 0)
