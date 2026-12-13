"""SDXL attention LoRA training on a private copy of the installed Diffusers components."""

from __future__ import annotations

import gc
import math
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import TextIO

import torch
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    EulerDiscreteScheduler,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK, cuda_device_allocation_lock
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.training.contracts import (
    LoRADatasetItem,
    LoRAHyperparameters,
    LoRATrainingProgress,
    LoRATrainingRequest,
    LoRATrainingResult,
)
from invokeai.backend.training.trainer import BaseLoRATrainer, LoRATrainingCallbacks, LoRATrainingCanceledError
from invokeai.backend.util.devices import TorchDevice


class _LoRALinear(nn.Module):
    """Keep trainable weights in fp32, even with a half precision UNet."""

    def __init__(self, base: nn.Linear, hp: LoRAHyperparameters, generator: torch.Generator):
        super().__init__()
        self.base = base
        self.scale = hp.alpha / hp.rank
        down = torch.randn(hp.rank, base.in_features, generator=generator, dtype=torch.float32) / hp.rank
        self.down = nn.Parameter(down.to(base.weight.device))
        self.up = nn.Parameter(torch.zeros(base.out_features, hp.rank, device=base.weight.device, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = F.linear(F.linear(x.float(), self.down), self.up)
        return self.base(x) + (delta * self.scale).to(x.dtype)


def _attach(unet: UNet2DConditionModel, hp: LoRAHyperparameters, generator: torch.Generator) -> dict[str, _LoRALinear]:
    layers = {}
    unet.requires_grad_(False)
    for name, layer in list(unet.named_modules()):
        if isinstance(layer, nn.Linear) and name.endswith((".to_q", ".to_k", ".to_v", ".to_out.0")):
            adapter = _LoRALinear(layer, hp, generator)
            unet.set_submodule(name, adapter)
            layers["lora_unet_" + name.replace(".", "_")] = adapter
    if not layers:
        raise ValueError("No SDXL attention projections found")
    return layers


def _save(
    layers: dict[str, _LoRALinear], alpha: float, path: Path, cache: Path, callbacks: LoRATrainingCallbacks
) -> Path:
    _check(callbacks)
    weights = {}
    for key, layer in layers.items():
        weights[key + ".lora_down.weight"] = layer.down.detach().cpu()
        weights[key + ".lora_up.weight"] = layer.up.detach().cpu()
        weights[key + ".alpha"] = torch.tensor(alpha, dtype=torch.float32)
    temp = cache / "weights.safetensors"
    save_file(weights, temp)
    _check(callbacks)
    temp.replace(path)
    return path


def _check(callbacks: LoRATrainingCallbacks) -> None:
    if callbacks.check_canceled():
        raise LoRATrainingCanceledError("Training canceled")


def _load(path: Path, dtype: torch.dtype, callbacks: LoRATrainingCallbacks) -> StableDiffusionXLPipeline:
    # Explicit classes keep pipeline metadata from selecting arbitrary custom components.
    def component(cls, name: str):
        _check(callbacks)
        folder = path / name
        fp16 = any(folder.glob("*.fp16*.safetensors"))
        target = torch.float32 if name == "vae" else dtype
        untagged = any(file for file in folder.glob("*.safetensors") if ".fp16" not in file.name)
        variant = "fp16" if fp16 and (target == torch.float16 or not untagged) else None
        return cls.from_pretrained(
            folder, local_files_only=True, use_safetensors=True, variant=variant, torch_dtype=target
        ).eval()

    pipe = StableDiffusionXLPipeline(
        tokenizer=CLIPTokenizer.from_pretrained(path / "tokenizer", local_files_only=True),
        tokenizer_2=CLIPTokenizer.from_pretrained(path / "tokenizer_2", local_files_only=True),
        scheduler=EulerDiscreteScheduler.from_pretrained(path / "scheduler", local_files_only=True),
        vae=component(AutoencoderKL, "vae"),
        text_encoder=component(CLIPTextModel, "text_encoder"),
        text_encoder_2=component(CLIPTextModelWithProjection, "text_encoder_2"),
        unet=component(UNet2DConditionModel, "unet"),
        add_watermarker=False,
    )
    if pipe.unet.config.in_channels != 4 or pipe.scheduler.config.prediction_type not in ("epsilon", "v_prediction"):
        raise ValueError("Expected a standard SDXL base model with epsilon or velocity prediction")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _move(module: nn.Module, device: torch.device) -> None:
    # A concurrent accelerate load can redirect parameter registration to the meta device.
    with MODEL_LOAD_LOCK.read_lock(), cuda_device_allocation_lock(device):
        module.to(device)


@torch.no_grad()
def _prepare(
    pipe: StableDiffusionXLPipeline,
    items: list[LoRADatasetItem],
    hp: LoRAHyperparameters,
    cache: Path,
    device: torch.device,
    generator: torch.Generator,
    callbacks: LoRATrainingCallbacks,
) -> list[Path]:
    # Stage frozen encoders separately. Keep cache on disk to bound RAM even with large boards.
    _move(pipe.text_encoder, device)
    _move(pipe.text_encoder_2, device)
    previews = []
    prompts = (hp.sample_prompts or [items[0].caption]) if hp.sample_every_n_steps else []
    for i, caption in enumerate([item.caption for item in items] + prompts):
        _check(callbacks)
        hidden, _, pooled, _ = pipe.encode_prompt(caption, device=device, do_classifier_free_guidance=False)
        path = cache / f"text-{i}"
        save_file({"prompt_embeds": hidden.cpu(), "pooled_prompt_embeds": pooled.cpu()}, path)
        if i >= len(items):
            previews.append(path)
    pipe.text_encoder = pipe.text_encoder_2 = None
    size = hp.resolution
    _move(pipe.vae, device)
    pipe.vae.enable_tiling()
    for i, item in enumerate(items):
        _check(callbacks)
        with Image.open(item.image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image = ImageOps.fit(image, (size, size), method=Image.Resampling.LANCZOS)
        pixels = pipe.image_processor.preprocess(image).to(device)
        latent = pipe.vae.encode(pixels).latent_dist.sample(generator=generator) * pipe.vae.config.scaling_factor
        save_file({"latent": latent.cpu().contiguous()}, cache / f"image-{i}")
    _move(pipe.vae, torch.device("cpu"))
    return previews


@torch.no_grad()
def _sample(
    pipe: StableDiffusionXLPipeline,
    prompts: list[Path],
    request: LoRATrainingRequest,
    step: int,
    callbacks: LoRATrainingCallbacks,
) -> list[Path]:
    def on_step_end(_pipe, _step, _timestep, kwargs):
        _check(callbacks)
        return kwargs

    hp = request.hyperparameters
    pipe.unet.eval()
    _move(pipe.vae, pipe.unet.device)
    previews = []
    for i, prompt in enumerate(prompts):
        _check(callbacks)
        latents = pipe(
            **load_file(prompt),
            height=hp.resolution,
            width=hp.resolution,
            num_inference_steps=15,
            generator=torch.Generator().manual_seed(hp.seed),
            output_type="latent",
            callback_on_step_end=on_step_end,
        ).images
        pixels = pipe.vae.decode(latents.float() / pipe.vae.config.scaling_factor).sample
        image = pipe.image_processor.postprocess(pixels)[0]
        path = request.output_dir / f"sample-{step}-{i}.png"
        temp = prompt.parent / "preview.png"
        image.save(temp)
        _check(callbacks)
        temp.replace(path)
        previews.append(path)
    _move(pipe.vae, torch.device("cpu"))
    pipe.unet.train()
    return previews


def _optimizer(hp: LoRAHyperparameters, device: torch.device) -> type[torch.optim.Optimizer]:
    if hp.optimizer == "adamw8bit":
        if device.type != "cuda":
            raise ValueError("AdamW8bit requires CUDA. Select AdamW for this device.")
        try:
            from bitsandbytes.optim import AdamW8bit
        except ImportError as exc:
            raise ValueError("AdamW8bit requires bitsandbytes") from exc
        return AdamW8bit
    if hp.optimizer == "prodigy":
        try:
            from prodigyopt import Prodigy
        except ImportError as exc:
            raise ValueError("Prodigy requires prodigyopt") from exc
        return Prodigy
    return torch.optim.AdamW


def _loss(
    pipe: StableDiffusionXLPipeline,
    scheduler: DDPMScheduler,
    cache: Path,
    batch: list[int],
    generator: torch.Generator,
    size: int,
) -> torch.Tensor:
    device, dtype = pipe.unet.device, pipe.unet.dtype
    text = [load_file(cache / f"text-{i}") for i in batch]
    hidden = torch.cat([entry["prompt_embeds"] for entry in text]).to(device)
    pooled = torch.cat([entry["pooled_prompt_embeds"] for entry in text]).to(device)
    time_ids = torch.tensor([[size, size, 0, 0, size, size]], device=device, dtype=dtype).expand(len(batch), -1)
    latents = torch.cat([load_file(cache / f"image-{i}")["latent"] for i in batch]).to(device)
    noise = torch.randn(latents.shape, generator=generator, dtype=torch.float32).to(device)
    times = torch.randint(scheduler.config.num_train_timesteps, (len(batch),), generator=generator).to(device)
    noisy = scheduler.add_noise(latents, noise, times)
    prediction = pipe.unet(
        noisy.to(dtype),
        times,
        encoder_hidden_states=hidden,
        added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
    ).sample
    target = (
        scheduler.get_velocity(latents, noise, times) if scheduler.config.prediction_type == "v_prediction" else noise
    )
    return F.mse_loss(prediction.float(), target)


class SDXLLoRATrainer(BaseLoRATrainer):
    supported_base_models = frozenset({BaseModelType.StableDiffusionXL})

    def __init__(self, model_path: Path):
        self.model_path = model_path

    @torch.inference_mode(False)
    @torch.enable_grad()
    def train(
        self,
        request: LoRATrainingRequest,
        items: list[LoRADatasetItem],
        *,
        callbacks: LoRATrainingCallbacks | None = None,
    ) -> LoRATrainingResult:
        self.validate_request(request)
        if not items:
            raise ValueError("Training requires at least one image")
        callbacks = callbacks or LoRATrainingCallbacks()
        result = LoRATrainingResult(base_model_type=request.base_model_type, final_step=0, canceled=True)
        try:
            _check(callbacks)
            request.output_dir.mkdir(parents=True, exist_ok=True)
            with (
                TemporaryDirectory(dir=request.output_dir) as cache,
                (request.output_dir / "loss.csv").open("w", encoding="utf-8") as log,
            ):
                log.write("step,epoch,loss,learning_rate\n")
                try:
                    self._run(request, items, Path(cache), callbacks, result, log)
                except Exception as exc:
                    # Release device tensors and mapped cache files before Windows removes the directory.
                    traceback.clear_frames(exc.__traceback__)
                    raise
        except LoRATrainingCanceledError:
            pass
        finally:
            gc.collect()
            TorchDevice.empty_cache()
        return result

    def _run(
        self,
        request: LoRATrainingRequest,
        items: list[LoRADatasetItem],
        cache: Path,
        callbacks: LoRATrainingCallbacks,
        result: LoRATrainingResult,
        log: TextIO,
    ) -> None:
        hp = request.hyperparameters
        device = TorchDevice.choose_torch_device()
        dtype = {
            "auto": TorchDevice.choose_torch_dtype(device),
            "no": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[hp.mixed_precision]
        if device.type == "cpu" and dtype != torch.float32:
            raise ValueError("CPU training requires full precision")
        generator = torch.Generator().manual_seed(hp.seed)
        optimizer_cls = _optimizer(hp, device)
        with MODEL_LOAD_LOCK.write_lock():
            _check(callbacks)
            # Diffusers can leave its construction dtype in effect if a component fails to load.
            previous_dtype = torch.get_default_dtype()
            try:
                pipe = _load(self.model_path, dtype, callbacks)
            finally:
                torch.set_default_dtype(previous_dtype)
        previews = _prepare(pipe, items, hp, cache, device, generator, callbacks)
        _check(callbacks)
        _move(pipe.unet, device)
        pipe.unet.train()
        pipe.unet.enable_gradient_checkpointing()
        with MODEL_LOAD_LOCK.read_lock(), cuda_device_allocation_lock(device):
            layers = _attach(pipe.unet, hp, generator)
        params = [p for p in pipe.unet.parameters() if p.requires_grad]
        optimizer = optimizer_cls(params, lr=hp.learning_rate)
        scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
        scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
        order = [i for i, item in enumerate(items) for _ in range(item.repeats)]
        position = len(order)
        epoch = 0
        start = monotonic()
        while result.final_step < hp.max_train_steps:
            step = result.final_step + 1
            fraction = result.final_step / hp.max_train_steps
            multiplier = {"constant": 1, "linear": 1 - fraction, "cosine": (1 + math.cos(math.pi * fraction)) / 2}
            lr = hp.learning_rate * multiplier[hp.lr_scheduler]
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss = torch.zeros((), device=device, dtype=torch.float32)
            for _ in range(hp.gradient_accumulation_steps):
                _check(callbacks)
                batch = []
                for _ in range(hp.batch_size):
                    if position == len(order):
                        order = [order[i] for i in torch.randperm(len(order), generator=generator).tolist()]
                        position = 0
                        epoch += 1
                    batch.append(order[position])
                    position += 1
                value = _loss(pipe, scheduler, cache, batch, generator, hp.resolution) / hp.gradient_accumulation_steps
                scaler.scale(value).backward()
                loss += value.detach()
            _check(callbacks)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise ValueError("Non-finite training loss")
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=not scaler.is_enabled())
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scaler.get_scale() < scale:
                if scaler.get_scale() < 1e-6:
                    raise ValueError("Non-finite gradients in fp16 training")
                continue
            result.final_step = step
            result.loss_history.append((step, loss_value))
            log.write(f"{step},{epoch},{loss_value},{lr}\n")
            checkpoint = None
            if hp.save_every_n_steps and step % hp.save_every_n_steps == 0:
                checkpoint = _save(
                    layers, hp.alpha, request.output_dir / f"{request.output_name}-{step}.safetensors", cache, callbacks
                )
                result.checkpoint_paths.append(checkpoint)
            samples = []
            if hp.sample_every_n_steps and step % hp.sample_every_n_steps == 0:
                samples = _sample(pipe, previews, request, step, callbacks)
                result.sample_image_paths.extend(samples)
            callbacks.report_progress(
                LoRATrainingProgress(
                    step=step,
                    total_steps=hp.max_train_steps,
                    epoch=epoch,
                    loss=loss_value,
                    learning_rate=lr,
                    eta_seconds=(monotonic() - start) * (hp.max_train_steps - step) / step,
                    checkpoint_path=checkpoint,
                    sample_image_paths=samples,
                )
            )
        result.output_path = _save(
            layers, hp.alpha, request.output_dir / f"{request.output_name}.safetensors", cache, callbacks
        )
        result.canceled = False
