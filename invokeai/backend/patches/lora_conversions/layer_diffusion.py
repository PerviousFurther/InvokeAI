"""SDXL LayerDiffuse v1 UNet offsets in the native LyCORIS patcher's format."""

from typing import Any

import torch

_ATTN = "diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight::lora::1"
_CONV = "diffusion_model.input_blocks.4.1.transformer_blocks.0.ff.net.0.proj.weight::diff::0"
_SUFFIXES = {
    ".weight::lora::0": ".lora_up.weight",
    ".weight::lora::1": ".lora_down.weight",
    ".weight::diff::0": ".diff",
    ".bias::diff::0": ".diff_b",
}


def is_layer_diffusion_sdxl(state: dict[Any, Any]) -> bool:
    if _ATTN in state and tuple(state[_ATTN].shape) == (256, 2048):
        suffixes = (".weight::lora::0", ".weight::lora::1")
    elif (
        _CONV in state
        and tuple(state[_CONV].shape) == (5120, 640)
        and "diffusion_model.input_blocks.0.0.weight::diff::0" in state
        and tuple(state["diffusion_model.input_blocks.0.0.weight::diff::0"].shape) == (320, 4, 3, 3)
    ):
        suffixes = (".weight::diff::0", ".bias::diff::0")
    else:
        return False
    return all(
        isinstance(k, str)
        and k.startswith("diffusion_model.")
        and k.endswith(suffixes)
        and (
            k.removesuffix(suffixes[1]) + suffixes[0] in state
            if k.endswith(suffixes[1])
            else _CONV in state or k.removesuffix(suffixes[0]) + suffixes[1] in state
        )
        for k in state
    )


def convert_layer_diffusion_sdxl(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    converted = {}
    for key, tensor in state.items():
        suffix = next(k for k in _SUFFIXES if key.endswith(k))
        path = key.removeprefix("diffusion_model.").removesuffix(suffix).replace(".", "_")
        converted[f"lora_unet_{path}{_SUFFIXES[suffix]}"] = tensor
    return converted
