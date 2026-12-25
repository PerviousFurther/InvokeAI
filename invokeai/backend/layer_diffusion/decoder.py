"""SDXL LayerDiffuse v1 transparent decoder. Checkpoint layout and ARGB channel order:
https://github.com/lllyasviel/sd-forge-layerdiffuse/blob/main/lib_layerdiffusion/models.py
"""

from collections.abc import Callable
from pathlib import Path

import torch
from diffusers.models.unets.unet_2d_blocks import UNetMidBlock2D, get_down_block, get_up_block
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from torchvision.transforms.functional import to_tensor


class TransparentVAEDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (32, 32, 64, 128, 256, 512, 512)
        self.conv_in = nn.Conv2d(3, 32, 3, padding=1)
        self.latent_conv_in = nn.Conv2d(4, 64, 1)
        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        common = {
            "temb_channels": None,
            "resnet_groups": 4,
            "resnet_eps": 1e-5,
            "resnet_act_fn": "silu",
            "attention_head_dim": 8,
        }
        for i, width in enumerate(widths):
            prefix = "Attn" if i >= 4 else ""
            previous = widths[max(0, i - 1)]
            self.down_blocks.append(
                get_down_block(
                    prefix + "DownBlock2D",
                    2,
                    previous,
                    width,
                    add_downsample=i < 6,
                    downsample_padding=1,
                    downsample_type="conv",
                    **common,
                )
            )
            self.up_blocks.insert(
                0,
                get_up_block(
                    prefix + "UpBlock2D",
                    3,
                    previous,
                    width,
                    widths[min(6, i + 1)],
                    add_upsample=i > 0,
                    upsample_type="conv",
                    **common,
                ),
            )
        self.mid_block = UNetMidBlock2D(in_channels=512, **common)
        self.conv_norm_out = nn.GroupNorm(4, 32)
        self.conv_out = nn.Conv2d(32, 4, 3, padding=1)

    def forward(self, pixels: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(pixels)
        skips = [x]
        for i, block in enumerate(self.down_blocks):
            if i == 3:
                x = x + self.latent_conv_in(latents)
            x, additional = block(x, None)
            skips.extend(additional)
        x = self.mid_block(x, None)
        for block in self.up_blocks:
            x = block(x, tuple(skips[-3:]), None)
            del skips[-3:]
        return self.conv_out(nn.functional.silu(self.conv_norm_out(x))).clamp(0, 1)


def load_decoder(path: Path) -> TransparentVAEDecoder:
    with torch.device("meta"):
        decoder = TransparentVAEDecoder()
    decoder.load_state_dict(load_file(path), assign=True)
    return decoder.eval()


@torch.inference_mode()
def decode_rgba(
    decoder: TransparentVAEDecoder,
    device: torch.device,
    pixels: Image.Image,
    latents: torch.Tensor,
    progress: Callable[[float], None],
) -> Image.Image:
    width, height = pixels.size
    if tuple(latents.shape) != (1, 4, height // 8, width // 8) or width % 8 or height % 8:
        raise ValueError("Layer Diffusion needs one matching SDXL latent and RGB image")
    dtype = decoder.conv_in.weight.dtype
    result = Image.new("RGBA", pixels.size)
    # A 64px context border is discarded along internal seams. Six downsampling stages require 64px alignment.
    stride = 384
    for y in range(0, height, stride):
        for x in range(0, width, stride):
            progress((y + min(stride, height - y) * x / width) / height)
            left, top = max(0, x - 64), max(0, y - 64)
            right, bottom = min(width, x + stride + 64), min(height, y + stride + 64)
            rgb = to_tensor(pixels.crop((left, top, right, bottom))).unsqueeze(0)
            z = latents[:, :, top // 8 : bottom // 8, left // 8 : right // 8]
            pad_x, pad_y = (left - right) % 64, (top - bottom) % 64
            rgb = nn.functional.pad(rgb, (0, pad_x, 0, pad_y), "replicate").to(device=device, dtype=dtype)
            z = nn.functional.pad(z.float(), (0, pad_x // 8, 0, pad_y // 8), "replicate").to(device=device, dtype=dtype)
            argb = decoder(rgb, z)[0]
            rgba = argb[[1, 2, 3, 0]].movedim(0, -1).mul(255).round().byte().cpu().numpy()
            result.paste(
                Image.fromarray(rgba).crop(
                    (x - left, y - top, min(width, x + stride) - left, min(height, y + stride) - top)
                ),
                (x, y),
            )
    return result
