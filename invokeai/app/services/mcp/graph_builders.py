"""Graph builders for high-level MCP image and video generation/upscaling tools."""

from __future__ import annotations

import random
from typing import Any, Sequence

from invokeai.app.invocations.model import ModelIdentifierField, is_self_contained_sdnq_flux1_pipeline
from invokeai.app.services.model_records.model_records_base import UnknownModelException
from invokeai.app.services.shared.graph import Graph
from invokeai.app.util.misc import uuid_string
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.taxonomy import BaseModelType, ClipVariantType, ModelFormat, ModelType

SUPPORTED_IMAGE_BASES: tuple[BaseModelType, ...] = (
    BaseModelType.StableDiffusion1,
    BaseModelType.StableDiffusionXL,
    BaseModelType.Flux,
)

SUPPORTED_VIDEO_BASES: tuple[BaseModelType, ...] = (
    BaseModelType.Wan,
    BaseModelType.MiniMaxH3,
    BaseModelType.LTX2,
)

MINIMAX_H3_VALID_NUM_FRAMES: tuple[str, ...] = (
    "5",
    "90",
    "107",
    "124",
    "141",
    "158",
    "175",
    "192",
    "209",
    "226",
    "243",
    "260",
    "277",
    "294",
    "311",
    "328",
    "345",
)


class GraphBuildError(ValueError):
    """Raised when a high-level generation graph cannot be built from the requested inputs or installed models."""


def _model_id_dict(config: AnyModelConfig) -> dict[str, Any]:
    return ModelIdentifierField.from_config(config).model_dump(mode="json")


def _add_node(nodes: dict[str, dict[str, Any]], node_id: str, node_type: str, **fields: Any) -> str:
    payload: dict[str, Any] = {"id": node_id, "type": node_type}
    for key, value in fields.items():
        if value is not None:
            payload[key] = value
    nodes[node_id] = payload
    return node_id


def _add_edge(
    edges: list[dict[str, Any]],
    source_node: str,
    source_field: str,
    dest_node: str,
    dest_field: str,
    edge_type: str = "default",
) -> None:
    edge: dict[str, Any] = {
        "source": {"node_id": source_node, "field": source_field},
        "destination": {"node_id": dest_node, "field": dest_field},
    }
    if edge_type != "default":
        edge["type"] = edge_type
    edges.append(edge)


def resolve_model(
    model_store: Any,
    *,
    model_key: str | None = None,
    model_name: str | None = None,
    model_type: ModelType = ModelType.Main,
    allowed_bases: Sequence[BaseModelType] | None = None,
    role_description: str = "model",
) -> AnyModelConfig:
    """Resolve an installed model by key, exact/substring name, or first compatible installed model."""
    if model_key:
        try:
            config = model_store.get_model(model_key)
        except UnknownModelException as exc:
            raise GraphBuildError(f"Unknown {role_description} key '{model_key}'.") from exc
        if config.type != model_type:
            raise GraphBuildError(
                f"Model '{config.name}' ({config.key}) has type '{config.type.value}', expected '{model_type.value}'."
            )
        if allowed_bases is not None and config.base not in allowed_bases:
            bases = ", ".join(b.value for b in allowed_bases)
            raise GraphBuildError(
                f"Model '{config.name}' ({config.key}) has base '{config.base.value}', "
                f"which is not supported for this tool (supported: {bases}). "
                "Use `enqueue_graph` with `list_invocation_types`/`get_invocation_schema` for other architectures."
            )
        return config

    candidates: list[AnyModelConfig] = model_store.search_by_attr(model_type=model_type)
    if allowed_bases is not None:
        allowed_set = set(allowed_bases)
        candidates = [c for c in candidates if c.base in allowed_set]

    if model_name:
        needle = model_name.strip().lower()
        exact = [c for c in candidates if c.name.lower() == needle]
        if exact:
            return exact[0]
        partial = [c for c in candidates if needle in c.name.lower()]
        if len(partial) == 1:
            return partial[0]
        if len(partial) > 1:
            names = ", ".join(f"{c.name} ({c.key})" for c in partial[:5])
            raise GraphBuildError(
                f"Multiple {role_description}s match '{model_name}': {names}. Specify `model_key` to disambiguate."
            )
        raise GraphBuildError(
            f"No installed {role_description} matches '{model_name}'. Call `list_models` to inspect installed models."
        )

    if not candidates:
        bases_hint = f" ({', '.join(b.value for b in allowed_bases)})" if allowed_bases else ""
        raise GraphBuildError(
            f"No installed {role_description}{bases_hint} found. Install one with `install_model` or check `list_models`."
        )
    return candidates[0]


def _resolve_loras(
    model_store: Any,
    loras: Sequence[dict[str, Any]] | None,
    base: BaseModelType,
) -> list[tuple[AnyModelConfig, float]]:
    if not loras:
        return []
    resolved: list[tuple[AnyModelConfig, float]] = []
    seen_keys: set[str] = set()
    for entry in loras:
        lora_key = entry.get("model_key") or entry.get("key")
        lora_name = entry.get("model_name") or entry.get("name")
        if not lora_key and not lora_name:
            raise GraphBuildError("Each LoRA entry must specify `model_key` or `model_name`.")
        weight = float(entry.get("weight", 0.75))
        lora_cfg = resolve_model(
            model_store,
            model_key=lora_key,
            model_name=lora_name,
            model_type=ModelType.LoRA,
            allowed_bases=(base,),
            role_description=f"{base.value} LoRA",
        )
        if lora_cfg.key in seen_keys:
            raise GraphBuildError(f"Duplicate LoRA '{lora_cfg.name}' ({lora_cfg.key}).")
        seen_keys.add(lora_cfg.key)
        resolved.append((lora_cfg, weight))
    return resolved


def _resolve_flux_companions(
    model_store: Any,
    main_model: AnyModelConfig,
    *,
    t5_encoder_key: str | None = None,
    clip_embed_key: str | None = None,
    vae_key: str | None = None,
) -> tuple[AnyModelConfig | None, AnyModelConfig | None, AnyModelConfig | None]:
    """Resolve FLUX companion T5, CLIP-L, and VAE models when not bundled in a self-contained SDNQ pipeline."""
    if is_self_contained_sdnq_flux1_pipeline(main_model) and not (t5_encoder_key or clip_embed_key or vae_key):
        return None, None, None

    missing: list[str] = []

    if t5_encoder_key:
        t5 = resolve_model(
            model_store, model_key=t5_encoder_key, model_type=ModelType.T5Encoder, role_description="T5 encoder"
        )
    else:
        t5_list = model_store.search_by_attr(model_type=ModelType.T5Encoder)
        t5 = t5_list[0] if t5_list else None
        if t5 is None:
            missing.append("T5Encoder (type=t5_encoder)")

    if clip_embed_key:
        clip = resolve_model(
            model_store, model_key=clip_embed_key, model_type=ModelType.CLIPEmbed, role_description="CLIP-L encoder"
        )
    else:
        clip_list = model_store.search_by_attr(model_type=ModelType.CLIPEmbed)
        clip_l = [c for c in clip_list if getattr(c, "variant", None) == ClipVariantType.L]
        clip = clip_l[0] if clip_l else (clip_list[0] if clip_list else None)
        if clip is None:
            missing.append("CLIPEmbed Large (type=clip_embed, variant=large)")

    if vae_key:
        vae = resolve_model(model_store, model_key=vae_key, model_type=ModelType.VAE, role_description="FLUX VAE")
    else:
        vae_list = model_store.search_by_attr(model_type=ModelType.VAE, base_model=BaseModelType.Flux)
        vae = vae_list[0] if vae_list else None
        if vae is None:
            missing.append("FLUX VAE (type=vae, base=flux)")

    if missing:
        raise GraphBuildError(
            f"FLUX model '{main_model.name}' requires companion models that are not installed: {', '.join(missing)}. "
            "Install them via `list_starter_models` + `install_model`."
        )
    return t5, clip, vae


def _build_sd1_or_sdxl_branch(
    *,
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    prefix: str,
    model_loader_id: str,
    unet_source_id: str,
    clip_source_id: str,
    clip2_source_id: str | None,
    is_sdxl: bool,
    prompt_node_id: str | None,
    prompt_literal: str | None,
    negative_prompt_node_id: str,
    seed_node_id: str,
    seed_field: str,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    scheduler: str,
    denoising_start: float,
    init_image_source: tuple[str, str] | None,
    init_image_name: str | None,
    mask_source: tuple[str, str] | None,
    is_intermediate: bool,
    board_id: str | None,
) -> str:
    pos_id = f"{prefix}pos_cond"
    neg_id = f"{prefix}neg_cond"
    if is_sdxl:
        _add_node(
            nodes,
            pos_id,
            "sdxl_compel_prompt",
            original_width=width,
            original_height=height,
            target_width=width,
            target_height=height,
            prompt=prompt_literal if prompt_node_id is None else None,
        )
        _add_node(
            nodes,
            neg_id,
            "sdxl_compel_prompt",
            original_width=width,
            original_height=height,
            target_width=width,
            target_height=height,
        )
        _add_edge(edges, clip_source_id, "clip", pos_id, "clip")
        _add_edge(edges, clip2_source_id or model_loader_id, "clip2", pos_id, "clip2")
        _add_edge(edges, clip_source_id, "clip", neg_id, "clip")
        _add_edge(edges, clip2_source_id or model_loader_id, "clip2", neg_id, "clip2")
    else:
        _add_node(nodes, pos_id, "compel", prompt=prompt_literal if prompt_node_id is None else None)
        _add_node(nodes, neg_id, "compel")
        _add_edge(edges, clip_source_id, "clip", pos_id, "clip")
        _add_edge(edges, clip_source_id, "clip", neg_id, "clip")

    if prompt_node_id is not None:
        _add_edge(edges, prompt_node_id, "value", pos_id, "prompt")
    _add_edge(edges, negative_prompt_node_id, "value", neg_id, "prompt")

    noise_id = _add_node(nodes, f"{prefix}noise", "noise", width=width, height=height, use_cpu=True)
    _add_edge(edges, seed_node_id, seed_field, noise_id, "seed")

    denoise_id = _add_node(
        nodes,
        f"{prefix}denoise_latents",
        "denoise_latents",
        steps=steps,
        cfg_scale=cfg_scale,
        scheduler=scheduler,
        denoising_start=denoising_start,
        denoising_end=1.0,
    )
    _add_edge(edges, unet_source_id, "unet", denoise_id, "unet")
    _add_edge(edges, pos_id, "conditioning", denoise_id, "positive_conditioning")
    _add_edge(edges, neg_id, "conditioning", denoise_id, "negative_conditioning")
    _add_edge(edges, noise_id, "noise", denoise_id, "noise")

    if init_image_source is not None or init_image_name is not None:
        i2l_id = _add_node(
            nodes,
            f"{prefix}i2l",
            "i2l",
            image={"image_name": init_image_name} if init_image_name is not None else None,
        )
        _add_edge(edges, model_loader_id, "vae", i2l_id, "vae")
        if init_image_source is not None:
            _add_edge(edges, init_image_source[0], init_image_source[1], i2l_id, "image")
        _add_edge(edges, i2l_id, "latents", denoise_id, "latents")

    if mask_source is not None:
        mask_id = _add_node(nodes, f"{prefix}denoise_mask", "create_denoise_mask")
        _add_edge(edges, model_loader_id, "vae", mask_id, "vae")
        _add_edge(edges, mask_source[0], mask_source[1], mask_id, "mask")
        if init_image_source is not None:
            _add_edge(edges, init_image_source[0], init_image_source[1], mask_id, "image")
        _add_edge(edges, mask_id, "denoise_mask", denoise_id, "denoise_mask")

    l2i_id = _add_node(
        nodes,
        f"{prefix}l2i",
        "l2i",
        is_intermediate=is_intermediate,
        use_cache=False,
        board={"board_id": board_id} if (board_id and not is_intermediate) else None,
    )
    _add_edge(edges, denoise_id, "latents", l2i_id, "latents")
    _add_edge(edges, model_loader_id, "vae", l2i_id, "vae")
    return l2i_id


def _build_flux_branch(
    *,
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    prefix: str,
    model_loader_id: str,
    transformer_source_id: str,
    clip_source_id: str,
    t5_source_id: str,
    prompt_node_id: str | None,
    prompt_literal: str | None,
    seed_node_id: str,
    seed_field: str,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    t5_max_seq_len: int,
    denoising_start: float,
    init_image_source: tuple[str, str] | None,
    init_image_name: str | None,
    is_intermediate: bool,
    board_id: str | None,
) -> str:
    pos_id = _add_node(
        nodes,
        f"{prefix}pos_cond",
        "flux_text_encoder",
        t5_max_seq_len=t5_max_seq_len,
        prompt=prompt_literal if prompt_node_id is None else None,
    )
    _add_edge(edges, clip_source_id, "clip", pos_id, "clip")
    _add_edge(edges, t5_source_id, "t5_encoder", pos_id, "t5_encoder")
    if prompt_node_id is not None:
        _add_edge(edges, prompt_node_id, "value", pos_id, "prompt")

    denoise_id = _add_node(
        nodes,
        f"{prefix}flux_denoise",
        "flux_denoise",
        width=width,
        height=height,
        num_steps=steps,
        guidance=guidance,
        denoising_start=denoising_start,
        denoising_end=1.0,
    )
    _add_edge(edges, transformer_source_id, "transformer", denoise_id, "transformer")
    _add_edge(edges, pos_id, "conditioning", denoise_id, "positive_text_conditioning")
    _add_edge(edges, seed_node_id, seed_field, denoise_id, "seed")

    if init_image_source is not None or init_image_name is not None:
        enc_id = _add_node(
            nodes,
            f"{prefix}flux_vae_encode",
            "flux_vae_encode",
            image={"image_name": init_image_name} if init_image_name is not None else None,
        )
        _add_edge(edges, model_loader_id, "vae", enc_id, "vae")
        if init_image_source is not None:
            _add_edge(edges, init_image_source[0], init_image_source[1], enc_id, "image")
        _add_edge(edges, enc_id, "latents", denoise_id, "latents")

    decode_id = _add_node(
        nodes,
        f"{prefix}flux_vae_decode",
        "flux_vae_decode",
        is_intermediate=is_intermediate,
        use_cache=False,
        board={"board_id": board_id} if (board_id and not is_intermediate) else None,
    )
    _add_edge(edges, denoise_id, "latents", decode_id, "latents")
    _add_edge(edges, model_loader_id, "vae", decode_id, "vae")
    return decode_id


def build_image_generation_graph(
    model_store: Any,
    *,
    prompt: str,
    negative_prompt: str = "",
    model_key: str | None = None,
    model_name: str | None = None,
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    cfg_scale: float | None = None,
    guidance: float | None = None,
    scheduler: str = "euler",
    seed: int | None = None,
    init_image_name: str | None = None,
    denoising_strength: float = 0.75,
    loras: Sequence[dict[str, Any]] | None = None,
    adetailer: Sequence[dict[str, Any]] | None = None,
    board_id: str | None = None,
    t5_encoder_key: str | None = None,
    clip_embed_key: str | None = None,
    vae_key: str | None = None,
) -> tuple[Graph, dict[str, Any]]:
    """Build an InvokeAI image generation Graph supporting SD 1.5, SDXL, FLUX, img2img, LoRAs, and ADetailer."""
    main_model = resolve_model(
        model_store,
        model_key=model_key,
        model_name=model_name,
        model_type=ModelType.Main,
        allowed_bases=SUPPORTED_IMAGE_BASES,
        role_description="image main model",
    )
    base = main_model.base
    is_sdxl = base == BaseModelType.StableDiffusionXL
    is_flux = base == BaseModelType.Flux

    default_dim = 512 if base == BaseModelType.StableDiffusion1 else 1024
    eff_width = width if width is not None else default_dim
    eff_height = height if height is not None else default_dim
    multiple = 16 if is_flux else 8
    if eff_width <= 0 or eff_height <= 0 or eff_width % multiple != 0 or eff_height % multiple != 0:
        raise GraphBuildError(f"width and height must be positive multiples of {multiple} for {base.value}.")

    is_schnell = is_flux and str(getattr(main_model, "variant", "")).lower().endswith("schnell")
    eff_steps = steps if steps is not None else (4 if is_schnell else (20 if is_flux else 30))
    eff_cfg = cfg_scale if cfg_scale is not None else 7.5
    eff_guidance = guidance if guidance is not None else 4.0
    eff_seed = seed if seed is not None else random.randint(0, 2**32 - 1)
    if not (0.0 < denoising_strength <= 1.0):
        raise GraphBuildError("denoising_strength must be in (0, 1].")
    denoising_start = round(1.0 - denoising_strength, 6) if init_image_name else 0.0

    resolved_loras = _resolve_loras(model_store, loras, base)
    adetailer_passes = list(adetailer or [])

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    pos_str_id = _add_node(nodes, "positive_prompt", "string", value=prompt)
    neg_str_id = _add_node(nodes, "negative_prompt", "string", value=negative_prompt)
    seed_int_id = _add_node(nodes, "seed", "integer", value=eff_seed)

    has_adetailer = len(adetailer_passes) > 0

    if is_flux:
        t5_cfg, clip_cfg, vae_cfg = _resolve_flux_companions(
            model_store,
            main_model,
            t5_encoder_key=t5_encoder_key,
            clip_embed_key=clip_embed_key,
            vae_key=vae_key,
        )
        loader_id = _add_node(
            nodes,
            "model_loader",
            "flux_model_loader",
            model=_model_id_dict(main_model),
            t5_encoder_model=_model_id_dict(t5_cfg) if t5_cfg else None,
            clip_embed_model=_model_id_dict(clip_cfg) if clip_cfg else None,
            vae_model=_model_id_dict(vae_cfg) if vae_cfg else None,
        )
        tx_src = loader_id
        clip_src = loader_id
        t5_src = loader_id
        for idx, (lora_cfg, weight) in enumerate(resolved_loras):
            lid = _add_node(nodes, f"lora_{idx}", "flux_lora_loader", lora=_model_id_dict(lora_cfg), weight=weight)
            _add_edge(edges, tx_src, "transformer", lid, "transformer")
            _add_edge(edges, clip_src, "clip", lid, "clip")
            _add_edge(edges, t5_src, "t5_encoder", lid, "t5_encoder")
            tx_src = clip_src = t5_src = lid

        t5_max_seq_len = 256 if is_schnell else 512
        base_out_id = _build_flux_branch(
            nodes=nodes,
            edges=edges,
            prefix="",
            model_loader_id=loader_id,
            transformer_source_id=tx_src,
            clip_source_id=clip_src,
            t5_source_id=t5_src,
            prompt_node_id=pos_str_id,
            prompt_literal=None,
            seed_node_id=seed_int_id,
            seed_field="value",
            width=eff_width,
            height=eff_height,
            steps=eff_steps,
            guidance=eff_guidance,
            t5_max_seq_len=t5_max_seq_len,
            denoising_start=denoising_start,
            init_image_source=None,
            init_image_name=init_image_name,
            is_intermediate=has_adetailer,
            board_id=board_id,
        )
    else:
        loader_type = "sdxl_model_loader" if is_sdxl else "main_model_loader"
        loader_id = _add_node(nodes, "model_loader", loader_type, model=_model_id_dict(main_model))
        unet_src = loader_id
        clip_src = loader_id
        clip2_src = loader_id if is_sdxl else None
        for idx, (lora_cfg, weight) in enumerate(resolved_loras):
            lora_type = "sdxl_lora_loader" if is_sdxl else "lora_loader"
            lid = _add_node(nodes, f"lora_{idx}", lora_type, lora=_model_id_dict(lora_cfg), weight=weight)
            _add_edge(edges, unet_src, "unet", lid, "unet")
            _add_edge(edges, clip_src, "clip", lid, "clip")
            if is_sdxl and clip2_src is not None:
                _add_edge(edges, clip2_src, "clip2", lid, "clip2")
                clip2_src = lid
            unet_src = clip_src = lid

        base_out_id = _build_sd1_or_sdxl_branch(
            nodes=nodes,
            edges=edges,
            prefix="",
            model_loader_id=loader_id,
            unet_source_id=unet_src,
            clip_source_id=clip_src,
            clip2_source_id=clip2_src,
            is_sdxl=is_sdxl,
            prompt_node_id=pos_str_id,
            prompt_literal=None,
            negative_prompt_node_id=neg_str_id,
            seed_node_id=seed_int_id,
            seed_field="value",
            width=eff_width,
            height=eff_height,
            steps=eff_steps,
            cfg_scale=eff_cfg,
            scheduler=scheduler,
            denoising_start=denoising_start,
            init_image_source=None,
            init_image_name=init_image_name,
            mask_source=None,
            is_intermediate=has_adetailer,
            board_id=board_id,
        )

    final_output_node_id = base_out_id
    if has_adetailer:
        if len(adetailer_passes) > 3:
            raise GraphBuildError("At most 3 ADetailer passes are supported.")
        frame_node, frame_field = base_out_id, "image"
        for pass_idx, ad_pass in enumerate(adetailer_passes):
            detector = str(ad_pass.get("detector", "face"))
            if detector not in ("face", "hand"):
                raise GraphBuildError(f"ADetailer detector must be 'face' or 'hand', got '{detector}'.")
            confidence = float(ad_pass.get("confidence", 0.3))
            max_detections = int(ad_pass.get("max_detections", 2))
            padding_px = int(ad_pass.get("padding_px", 32))
            resolution = int(ad_pass.get("resolution", 512 if base == BaseModelType.StableDiffusion1 else 768))
            if resolution < 256 or resolution > 1536 or resolution % 64 != 0:
                raise GraphBuildError("ADetailer resolution must be a multiple of 64 between 256 and 1536.")
            ad_strength = float(ad_pass.get("strength", 0.4))
            if not (0.0 < ad_strength <= 1.0):
                raise GraphBuildError("ADetailer strength must be in (0, 1].")
            ad_denoise_start = round(1.0 - ad_strength, 6)
            ad_prompt = ad_pass.get("prompt")
            ad_steps = int(ad_pass.get("steps", eff_steps))

            p = f"detailer_{pass_idx}"
            det_id = _add_node(
                nodes,
                f"{p}_detect",
                "yolo_detect",
                model=detector,
                confidence=confidence,
                max_detections=max_detections,
            )
            _add_edge(edges, frame_node, frame_field, det_id, "image")

            init_state_id = _add_node(nodes, f"{p}_initial", "state_set", key="image")
            _add_edge(edges, frame_node, frame_field, init_state_id, "value")

            loop_id = _add_node(nodes, f"{p}_loop", "for")
            _add_edge(edges, init_state_id, "state", loop_id, "state")
            _add_edge(edges, det_id, "collection", loop_id, "collection")

            curr_id = _add_node(nodes, f"{p}_current", "state_get", key="image")
            _add_edge(edges, loop_id, "state", curr_id, "state")

            crop_id = _add_node(
                nodes,
                f"{p}_crop",
                "detailer_prepare_crop",
                pass_index=pass_idx,
                padding_px=padding_px,
                resolution=resolution,
            )
            _add_edge(edges, curr_id, "value", crop_id, "image")
            _add_edge(edges, loop_id, "index", crop_id, "index")
            _add_edge(edges, seed_int_id, "value", crop_id, "seed")
            _add_edge(edges, det_id, "collection", crop_id, "boxes")

            if is_flux:
                refined_id = _build_flux_branch(
                    nodes=nodes,
                    edges=edges,
                    prefix=f"{p}_",
                    model_loader_id=loader_id,
                    transformer_source_id=tx_src,
                    clip_source_id=clip_src,
                    t5_source_id=t5_src,
                    prompt_node_id=None if ad_prompt else pos_str_id,
                    prompt_literal=ad_prompt,
                    seed_node_id=crop_id,
                    seed_field="seed",
                    width=resolution,
                    height=resolution,
                    steps=ad_steps,
                    guidance=eff_guidance,
                    t5_max_seq_len=256 if is_schnell else 512,
                    denoising_start=ad_denoise_start,
                    init_image_source=(crop_id, "image"),
                    init_image_name=None,
                    is_intermediate=True,
                    board_id=None,
                )
            else:
                refined_id = _build_sd1_or_sdxl_branch(
                    nodes=nodes,
                    edges=edges,
                    prefix=f"{p}_",
                    model_loader_id=loader_id,
                    unet_source_id=unet_src,
                    clip_source_id=clip_src,
                    clip2_source_id=clip2_src,
                    is_sdxl=is_sdxl,
                    prompt_node_id=None if ad_prompt else pos_str_id,
                    prompt_literal=ad_prompt,
                    negative_prompt_node_id=neg_str_id,
                    seed_node_id=crop_id,
                    seed_field="seed",
                    width=resolution,
                    height=resolution,
                    steps=ad_steps,
                    cfg_scale=eff_cfg,
                    scheduler=scheduler,
                    denoising_start=ad_denoise_start,
                    init_image_source=(crop_id, "image"),
                    init_image_name=None,
                    mask_source=(crop_id, "mask"),
                    is_intermediate=True,
                    board_id=None,
                )

            blend_id = _add_node(nodes, f"{p}_blend", "detailer_composite", is_intermediate=True)
            _add_edge(edges, curr_id, "value", blend_id, "image")
            _add_edge(edges, crop_id, "bounds", blend_id, "bounds")
            _add_edge(edges, crop_id, "mask", blend_id, "mask")
            _add_edge(edges, refined_id, "image", blend_id, "refined")

            updated_id = _add_node(nodes, f"{p}_updated", "state_set", key="image")
            _add_edge(edges, blend_id, "image", updated_id, "value")

            ret_id = _add_node(nodes, f"{p}_return", "for_return")
            _add_edge(edges, loop_id, "loop_linkage", ret_id, "loop_linkage", edge_type="loop_linkage")
            _add_edge(edges, updated_id, "state", ret_id, "state")

            final_state_id = _add_node(nodes, f"{p}_final", "state_get", key="image")
            _add_edge(edges, loop_id, "final_state", final_state_id, "state")
            frame_node, frame_field = final_state_id, "value"

        save_id = _add_node(
            nodes,
            "save_image",
            "save_image",
            is_intermediate=False,
            use_cache=False,
            board={"board_id": board_id} if board_id else None,
        )
        _add_edge(edges, frame_node, frame_field, save_id, "image")
        final_output_node_id = save_id

    graph = Graph.model_validate({"id": f"mcp_image_{uuid_string()}", "nodes": nodes, "edges": edges})
    summary = {
        "model_key": main_model.key,
        "model_name": main_model.name,
        "base_model": base.value,
        "width": eff_width,
        "height": eff_height,
        "steps": eff_steps,
        "seed": eff_seed,
        "output_node_id": final_output_node_id,
    }
    return graph, summary


def _resolve_upscaler_model(model_store: Any, upscale_model_key: str | None) -> AnyModelConfig:
    if upscale_model_key:
        return resolve_model(
            model_store,
            model_key=upscale_model_key,
            model_type=ModelType.SpandrelImageToImage,
            role_description="Spandrel upscale model",
        )
    candidates = model_store.search_by_attr(model_type=ModelType.SpandrelImageToImage)
    if not candidates:
        raise GraphBuildError(
            "No installed Spandrel upscaler model found (type=spandrel_image_to_image). "
            "Install one via `list_starter_models` + `install_model`."
        )
    # Prefer models whose metadata indicates scale > 1 when available.
    for candidate in candidates:
        if (getattr(candidate, "scale", None) or 2) > 1:
            return candidate
    return candidates[0]


def build_upscale_image_graph(
    model_store: Any,
    *,
    image_name: str,
    upscale_model_key: str | None = None,
    scale: float | None = None,
    tile_size: int = 512,
    board_id: str | None = None,
) -> tuple[Graph, dict[str, Any]]:
    """Build a Spandrel image upscaling graph."""
    upscaler = _resolve_upscaler_model(model_store, upscale_model_key)
    nodes: dict[str, dict[str, Any]] = {}
    if scale is not None:
        if not (0.0 < scale <= 16.0):
            raise GraphBuildError("scale must be in (0, 16].")
        out_id = _add_node(
            nodes,
            "upscale_output",
            "spandrel_image_to_image_autoscale",
            image={"image_name": image_name},
            image_to_image_model=_model_id_dict(upscaler),
            scale=scale,
            tile_size=tile_size,
            is_intermediate=False,
            use_cache=False,
            board={"board_id": board_id} if board_id else None,
        )
    else:
        out_id = _add_node(
            nodes,
            "upscale_output",
            "spandrel_image_to_image",
            image={"image_name": image_name},
            image_to_image_model=_model_id_dict(upscaler),
            tile_size=tile_size,
            is_intermediate=False,
            use_cache=False,
            board={"board_id": board_id} if board_id else None,
        )
    graph = Graph.model_validate({"id": f"mcp_upscale_image_{uuid_string()}", "nodes": nodes, "edges": []})
    return graph, {
        "upscale_model_key": upscaler.key,
        "upscale_model_name": upscaler.name,
        "scale": scale,
        "output_node_id": out_id,
    }


def build_upscale_video_graph(
    model_store: Any,
    *,
    video_name: str,
    upscale_model_key: str | None = None,
    scale: float = 2.0,
    tile_size: int = 512,
    board_id: str | None = None,
) -> tuple[Graph, dict[str, Any]]:
    """Build a Spandrel video upscaling graph."""
    if not (1.5 <= scale <= 4.0):
        raise GraphBuildError("Video upscale `scale` must be between 1.5 and 4.0.")
    upscaler = _resolve_upscaler_model(model_store, upscale_model_key)
    nodes: dict[str, dict[str, Any]] = {}
    out_id = _add_node(
        nodes,
        "video_output",
        "spandrel_video_upscale",
        video={"video_name": video_name},
        spandrel_model=_model_id_dict(upscaler),
        scale=scale,
        tile_size=tile_size,
        is_intermediate=False,
        use_cache=False,
        board={"board_id": board_id} if board_id else None,
    )
    graph = Graph.model_validate({"id": f"mcp_upscale_video_{uuid_string()}", "nodes": nodes, "edges": []})
    return graph, {
        "upscale_model_key": upscaler.key,
        "upscale_model_name": upscaler.name,
        "scale": scale,
        "output_node_id": out_id,
    }


def _find_diffusers_component_source(model_store: Any, base: BaseModelType) -> AnyModelConfig | None:
    mains = model_store.search_by_attr(model_type=ModelType.Main, base_model=base, model_format=ModelFormat.Diffusers)
    return mains[0] if mains else None


def _attach_post_video_upscale(
    model_store: Any,
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    *,
    video_node_id: str,
    post_upscale_model_key: str | None,
    post_upscale_scale: float,
    board_id: str | None,
) -> str:
    if not post_upscale_model_key:
        if board_id:
            nodes[video_node_id]["board"] = {"board_id": board_id}
        return video_node_id
    if not (1.5 <= post_upscale_scale <= 4.0):
        raise GraphBuildError("post_upscale_scale must be between 1.5 and 4.0.")
    upscaler = _resolve_upscaler_model(model_store, post_upscale_model_key)
    nodes[video_node_id]["is_intermediate"] = True
    nodes[video_node_id].pop("board", None)
    up_id = _add_node(
        nodes,
        "post_video_upscale",
        "spandrel_video_upscale",
        spandrel_model=_model_id_dict(upscaler),
        scale=post_upscale_scale,
        is_intermediate=False,
        use_cache=False,
        board={"board_id": board_id} if board_id else None,
    )
    _add_edge(edges, video_node_id, "video", up_id, "video")
    return up_id


def build_video_generation_graph(
    model_store: Any,
    *,
    prompt: str,
    negative_prompt: str = "",
    model_key: str | None = None,
    model_name: str | None = None,
    first_frame_image_name: str | None = None,
    last_frame_image_name: str | None = None,
    source_video_name: str | None = None,
    width: int | None = None,
    height: int | None = None,
    num_frames: int | None = None,
    fps: int | None = None,
    steps: int | None = None,
    cfg_scale: float | None = None,
    seed: int | None = None,
    loras: Sequence[dict[str, Any]] | None = None,
    board_id: str | None = None,
    post_upscale_model_key: str | None = None,
    post_upscale_scale: float = 2.0,
) -> tuple[Graph, dict[str, Any]]:
    """Build a video generation Graph for Wan 2.2, MiniMax H3, or LTX-2."""
    main_model = resolve_model(
        model_store,
        model_key=model_key,
        model_name=model_name,
        model_type=ModelType.Main,
        allowed_bases=SUPPORTED_VIDEO_BASES,
        role_description="video main model",
    )
    base = main_model.base
    eff_seed = seed if seed is not None else random.randint(0, 2**32 - 1)
    resolved_loras = _resolve_loras(model_store, loras, base)

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    pos_str_id = _add_node(nodes, "positive_prompt", "string", value=prompt)
    neg_str_id = _add_node(nodes, "negative_prompt", "string", value=negative_prompt)
    seed_int_id = _add_node(nodes, "seed", "integer", value=eff_seed)

    if base == BaseModelType.Wan:
        eff_width = width or 832
        eff_height = height or 480
        eff_frames = num_frames or 81
        eff_fps = fps or 16
        eff_steps = steps or 30
        eff_cfg = cfg_scale if cfg_scale is not None else 5.0

        is_single_file = getattr(main_model, "format", None) != ModelFormat.Diffusers
        component_source = _find_diffusers_component_source(model_store, BaseModelType.Wan) if is_single_file else None
        vae_list = model_store.search_by_attr(model_type=ModelType.VAE, base_model=BaseModelType.Wan)
        t5_list = model_store.search_by_attr(model_type=ModelType.WanT5Encoder)
        vae_cfg = vae_list[0] if (is_single_file and vae_list) else None
        t5_cfg = t5_list[0] if (is_single_file and t5_list) else None

        if is_single_file and not component_source and (vae_cfg is None or t5_cfg is None):
            missing = []
            if vae_cfg is None:
                missing.append("Wan VAE (type=vae, base=wan)")
            if t5_cfg is None:
                missing.append("Wan T5 Encoder (type=wan_t5_encoder)")
            raise GraphBuildError(
                f"Single-file Wan model '{main_model.name}' requires either a Diffusers Wan component source or "
                f"standalone components: {', '.join(missing)}."
            )

        loader_id = _add_node(
            nodes,
            "model_loader",
            "wan_model_loader",
            model=_model_id_dict(main_model),
            component_source=_model_id_dict(component_source) if component_source else None,
            vae_model=_model_id_dict(vae_cfg) if vae_cfg else None,
            wan_t5_encoder_model=_model_id_dict(t5_cfg) if t5_cfg else None,
        )
        tx_src = loader_id
        for idx, (lora_cfg, weight) in enumerate(resolved_loras):
            lid = _add_node(nodes, f"lora_{idx}", "wan_lora_loader", lora=_model_id_dict(lora_cfg), weight=weight)
            _add_edge(edges, tx_src, "transformer", lid, "transformer")
            tx_src = lid

        pos_id = _add_node(nodes, "pos_cond", "wan_text_encoder")
        neg_id = _add_node(nodes, "neg_cond", "wan_text_encoder")
        _add_edge(edges, loader_id, "wan_t5_encoder", pos_id, "wan_t5_encoder")
        _add_edge(edges, loader_id, "wan_t5_encoder", neg_id, "wan_t5_encoder")
        _add_edge(edges, pos_str_id, "value", pos_id, "prompt")
        _add_edge(edges, neg_str_id, "value", neg_id, "prompt")

        denoise_id = _add_node(
            nodes,
            "denoise_latents",
            "wan_video_denoise",
            width=eff_width,
            height=eff_height,
            num_frames=eff_frames,
            steps=eff_steps,
            guidance_scale=eff_cfg,
        )
        _add_edge(edges, tx_src, "transformer", denoise_id, "transformer")
        _add_edge(edges, pos_id, "conditioning", denoise_id, "positive_conditioning")
        _add_edge(edges, neg_id, "conditioning", denoise_id, "negative_conditioning")
        _add_edge(edges, seed_int_id, "value", denoise_id, "seed")

        if source_video_name:
            extract_id = _add_node(
                nodes,
                "source_video",
                "extract_video_range",
                video={"video_name": source_video_name},
                start_frame=0,
                end_frame=-1,
                is_intermediate=True,
                use_cache=False,
            )
            last_frame_id = _add_node(
                nodes, "source_last_frame", "video_frame_extract", frame_index=-1, is_intermediate=True, use_cache=False
            )
            _add_edge(edges, extract_id, "video", last_frame_id, "video")

            ref_id = _add_node(
                nodes,
                "ref_image_encoder",
                "wan_ref_image_encoder",
                width=eff_width,
                height=eff_height,
                num_frames=eff_frames,
                end_image={"image_name": last_frame_image_name} if last_frame_image_name else None,
            )
            _add_edge(edges, loader_id, "vae", ref_id, "vae")
            _add_edge(edges, last_frame_id, "image", ref_id, "image")
            _add_edge(edges, ref_id, "ref_image", denoise_id, "ref_image")

            clip_id = _add_node(nodes, "extension_clip", "wan_l2v", is_intermediate=True, use_cache=False)
            fps_int_id = _add_node(nodes, "source_fps", "float_to_int", method="Nearest", multiple=1)
            _add_edge(edges, extract_id, "fps", fps_int_id, "value")
            _add_edge(edges, loader_id, "vae", clip_id, "vae")
            _add_edge(edges, denoise_id, "latents", clip_id, "latents")
            _add_edge(edges, fps_int_id, "value", clip_id, "fps")

            c1 = _add_node(nodes, "source_clip_collect", "collect")
            c2 = _add_node(nodes, "clips_to_join", "collect")
            _add_edge(edges, extract_id, "video", c1, "item")
            _add_edge(edges, c1, "collection", c2, "collection")
            _add_edge(edges, clip_id, "video", c2, "item")

            video_out_id = _add_node(
                nodes,
                "video_output",
                "video_concat",
                size_mismatch="match_first",
                transition="crossfade",
                transition_frames=2,
                is_intermediate=False,
                use_cache=False,
            )
            _add_edge(edges, c2, "collection", video_out_id, "videos")
            _add_edge(edges, fps_int_id, "value", video_out_id, "fps")
        else:
            if first_frame_image_name:
                ref_id = _add_node(
                    nodes,
                    "ref_image_encoder",
                    "wan_ref_image_encoder",
                    width=eff_width,
                    height=eff_height,
                    num_frames=eff_frames,
                    image={"image_name": first_frame_image_name},
                    end_image={"image_name": last_frame_image_name} if last_frame_image_name else None,
                )
                _add_edge(edges, loader_id, "vae", ref_id, "vae")
                _add_edge(edges, ref_id, "ref_image", denoise_id, "ref_image")

            video_out_id = _add_node(
                nodes, "video_output", "wan_l2v", fps=eff_fps, is_intermediate=False, use_cache=False
            )
            _add_edge(edges, loader_id, "vae", video_out_id, "vae")
            _add_edge(edges, denoise_id, "latents", video_out_id, "latents")

    elif base == BaseModelType.MiniMaxH3:
        eff_width = width if width is not None else 1344
        eff_height = height if height is not None else 768
        if eff_width <= 0 or eff_height <= 0 or eff_width % 32 != 0 or eff_height % 32 != 0:
            raise GraphBuildError("MiniMax H3 width and height must be positive multiples of 32.")
        eff_frames = num_frames if num_frames is not None else 141
        if str(eff_frames) not in MINIMAX_H3_VALID_NUM_FRAMES:
            raise GraphBuildError(
                f"MiniMax H3 num_frames must be one of {', '.join(MINIMAX_H3_VALID_NUM_FRAMES)} (got {eff_frames})."
            )
        eff_fps = 24
        eff_steps = steps or 30

        is_single_file = getattr(main_model, "format", None) != ModelFormat.Diffusers
        component_source = (
            _find_diffusers_component_source(model_store, BaseModelType.MiniMaxH3) if is_single_file else None
        )
        if is_single_file and component_source is None:
            raise GraphBuildError(
                f"Single-file MiniMax H3 transformer '{main_model.name}' requires an installed Diffusers MiniMax H3 "
                "components model."
            )

        loader_id = _add_node(
            nodes,
            "model_loader",
            "minimax_h3_model_loader",
            model=_model_id_dict(component_source or main_model),
            transformer_model=_model_id_dict(main_model) if is_single_file else None,
        )
        tx_src = loader_id
        for idx, (lora_cfg, weight) in enumerate(resolved_loras):
            lid = _add_node(
                nodes, f"lora_{idx}", "minimax_h3_lora_loader", lora=_model_id_dict(lora_cfg), weight=weight
            )
            _add_edge(edges, tx_src, "transformer", lid, "transformer")
            tx_src = lid

        pos_id = _add_node(
            nodes,
            "pos_cond",
            "minimax_h3_text_encoder",
            width=eff_width,
            height=eff_height,
            first_image={"image_name": first_frame_image_name}
            if (first_frame_image_name and not source_video_name)
            else None,
            last_image={"image_name": last_frame_image_name} if last_frame_image_name else None,
        )
        _add_edge(edges, loader_id, "text_encoder", pos_id, "text_encoder")
        _add_edge(edges, pos_str_id, "value", pos_id, "prompt")

        denoise_id = _add_node(
            nodes,
            "denoise_latents",
            "minimax_h3_denoise",
            width=eff_width,
            height=eff_height,
            num_frames=str(eff_frames),
            steps=eff_steps + 1,
        )
        _add_edge(edges, tx_src, "transformer", denoise_id, "transformer")
        _add_edge(edges, pos_id, "conditioning", denoise_id, "positive_conditioning")
        _add_edge(edges, seed_int_id, "value", denoise_id, "seed")

        if source_video_name or first_frame_image_name or last_frame_image_name:
            fc_id = _add_node(
                nodes,
                "frame_conditioning",
                "minimax_h3_frame_conditioning",
                width=eff_width,
                height=eff_height,
                first_image={"image_name": first_frame_image_name}
                if (first_frame_image_name and not source_video_name)
                else None,
                last_image={"image_name": last_frame_image_name} if last_frame_image_name else None,
            )
            _add_edge(edges, loader_id, "vae", fc_id, "vae")
            _add_edge(edges, fc_id, "frame_conditioning", denoise_id, "frame_conditioning")
        else:
            fc_id = None

        if source_video_name:
            extract_id = _add_node(
                nodes,
                "source_video",
                "extract_video_range",
                video={"video_name": source_video_name},
                start_frame=0,
                end_frame=-1,
                fps=24,
                is_intermediate=True,
                use_cache=False,
            )
            last_frame_id = _add_node(
                nodes, "source_last_frame", "video_frame_extract", frame_index=-1, is_intermediate=True, use_cache=False
            )
            _add_edge(edges, extract_id, "video", last_frame_id, "video")
            _add_edge(edges, last_frame_id, "image", pos_id, "first_image")
            if fc_id is not None:
                _add_edge(edges, last_frame_id, "image", fc_id, "first_image")

            clip_id = _add_node(
                nodes, "extension_clip", "minimax_h3_latents_to_video", is_intermediate=True, use_cache=False
            )
            _add_edge(edges, denoise_id, "video_latents", clip_id, "video_latents")
            _add_edge(edges, denoise_id, "audio_latents", clip_id, "audio_latents")
            _add_edge(edges, loader_id, "vae", clip_id, "vae")
            _add_edge(edges, loader_id, "audio_vae", clip_id, "audio_vae")

            c1 = _add_node(nodes, "source_clip_collect", "collect")
            c2 = _add_node(nodes, "clips_to_join", "collect")
            _add_edge(edges, extract_id, "video", c1, "item")
            _add_edge(edges, c1, "collection", c2, "collection")
            _add_edge(edges, clip_id, "video", c2, "item")

            video_out_id = _add_node(
                nodes,
                "video_output",
                "video_concat",
                size_mismatch="match_first",
                transition="crossfade",
                transition_frames=2,
                is_intermediate=False,
                use_cache=False,
            )
            _add_edge(edges, c2, "collection", video_out_id, "videos")
        else:
            video_out_id = _add_node(
                nodes, "video_output", "minimax_h3_latents_to_video", is_intermediate=False, use_cache=False
            )
            _add_edge(edges, denoise_id, "video_latents", video_out_id, "video_latents")
            _add_edge(edges, denoise_id, "audio_latents", video_out_id, "audio_latents")
            _add_edge(edges, loader_id, "vae", video_out_id, "vae")
            _add_edge(edges, loader_id, "audio_vae", video_out_id, "audio_vae")

    elif base == BaseModelType.LTX2:
        eff_width = width or 768
        eff_height = height or 512
        eff_frames = num_frames or 121
        eff_fps = fps or 24
        eff_steps = steps or 20
        eff_cfg = cfg_scale if cfg_scale is not None else 3.0

        is_single_file = getattr(main_model, "format", None) != ModelFormat.Diffusers
        component_source = _find_diffusers_component_source(model_store, BaseModelType.LTX2) if is_single_file else None
        if is_single_file and component_source is None:
            raise GraphBuildError(
                f"Single-file LTX-2 transformer '{main_model.name}' requires an installed LTX-2 Diffusers components model."
            )
        gemma_list = model_store.search_by_attr(model_type=ModelType.Gemma4Encoder, base_model=BaseModelType.LTX2)
        if not gemma_list:
            gemma_list = model_store.search_by_attr(model_type=ModelType.Gemma4Encoder)
        if not gemma_list:
            raise GraphBuildError(
                "LTX-2 requires an installed Gemma-4 text encoder (type=gemma4_encoder). "
                "Install it via `list_starter_models` + `install_model`."
            )
        gemma_cfg = gemma_list[0]

        loader_id = _add_node(
            nodes,
            "model_loader",
            "ltx2_model_loader",
            model=_model_id_dict(main_model),
            component_source=_model_id_dict(component_source) if component_source else None,
            text_encoder_model=_model_id_dict(gemma_cfg),
        )
        tx_src = loader_id
        for idx, (lora_cfg, weight) in enumerate(resolved_loras):
            lid = _add_node(nodes, f"lora_{idx}", "ltx2_lora_loader", lora=_model_id_dict(lora_cfg), weight=weight)
            _add_edge(edges, tx_src, "transformer", lid, "transformer")
            tx_src = lid

        encode_negative = eff_cfg > 1.0
        pos_id = _add_node(nodes, "pos_cond", "ltx2_text_encoder", encode_negative=encode_negative)
        _add_edge(edges, loader_id, "text_encoder", pos_id, "text_encoder")
        _add_edge(edges, pos_str_id, "value", pos_id, "prompt")
        if encode_negative:
            _add_edge(edges, neg_str_id, "value", pos_id, "negative_prompt")

        denoise_id = _add_node(
            nodes,
            "denoise_latents",
            "ltx2_denoise",
            width=eff_width,
            height=eff_height,
            num_frames=eff_frames,
            fps=eff_fps,
            steps=eff_steps,
            cfg_scale=eff_cfg if encode_negative else 1.0,
            audio_cfg_scale=None if encode_negative else 1.0,
        )
        _add_edge(edges, tx_src, "transformer", denoise_id, "transformer")
        _add_edge(edges, pos_id, "conditioning", denoise_id, "positive_conditioning")
        if encode_negative:
            _add_edge(edges, pos_id, "negative_conditioning", denoise_id, "negative_conditioning")
        _add_edge(edges, seed_int_id, "value", denoise_id, "seed")

        if first_frame_image_name and not source_video_name:
            ic_id = _add_node(
                nodes,
                "image_conditioning",
                "ltx2_image_conditioning",
                image={"image_name": first_frame_image_name},
                width=eff_width,
                height=eff_height,
                frame_index=0,
            )
            _add_edge(edges, loader_id, "vae", ic_id, "vae")
            _add_edge(edges, ic_id, "video_conditioning", denoise_id, "video_conditioning")

        if last_frame_image_name:
            lc_id = _add_node(
                nodes,
                "last_frame_conditioning",
                "ltx2_image_conditioning",
                image={"image_name": last_frame_image_name},
                width=eff_width,
                height=eff_height,
                frame_index=-1,
            )
            _add_edge(edges, loader_id, "vae", lc_id, "vae")
            _add_edge(edges, lc_id, "video_conditioning", denoise_id, "keyframe_conditioning")

        if source_video_name:
            clip_id = _add_node(
                nodes, "extension_clip", "ltx2_latents_to_video", fps=eff_fps, is_intermediate=True, use_cache=False
            )
            _add_edge(edges, denoise_id, "video_latents", clip_id, "video_latents")
            _add_edge(edges, denoise_id, "audio_latents", clip_id, "audio_latents")
            _add_edge(edges, loader_id, "vae", clip_id, "vae")
            _add_edge(edges, loader_id, "audio_vae", clip_id, "audio_vae")
            _add_edge(edges, loader_id, "vocoder", clip_id, "vocoder")

            extract_id = _add_node(
                nodes,
                "source_video",
                "extract_video_range",
                video={"video_name": source_video_name},
                start_frame=0,
                end_frame=-1,
                is_intermediate=True,
                use_cache=False,
            )
            ext_cond_id = _add_node(
                nodes,
                "extend_conditioning",
                "ltx2_extend_conditioning",
                video={"video_name": source_video_name},
                width=eff_width,
                height=eff_height,
            )
            _add_edge(edges, extract_id, "video", ext_cond_id, "video")
            _add_edge(edges, loader_id, "vae", ext_cond_id, "vae")
            _add_edge(edges, loader_id, "audio_vae", ext_cond_id, "audio_vae")
            _add_edge(edges, loader_id, "vocoder", ext_cond_id, "vocoder")
            _add_edge(edges, extract_id, "fps", ext_cond_id, "fps")
            _add_edge(edges, ext_cond_id, "video_conditioning", denoise_id, "video_conditioning")
            _add_edge(edges, ext_cond_id, "audio_conditioning", denoise_id, "audio_prefix_conditioning")
            _add_edge(edges, extract_id, "fps", denoise_id, "fps")
            _add_edge(edges, extract_id, "fps", clip_id, "fps")

            c1 = _add_node(nodes, "source_clip_collect", "collect")
            c2 = _add_node(nodes, "clips_to_join", "collect")
            _add_edge(edges, extract_id, "video", c1, "item")
            _add_edge(edges, c1, "collection", c2, "collection")
            _add_edge(edges, clip_id, "video", c2, "item")

            video_out_id = _add_node(
                nodes,
                "video_output",
                "video_concat",
                size_mismatch="match_first",
                transition="crossfade",
                is_intermediate=False,
                use_cache=False,
            )
            _add_edge(edges, c2, "collection", video_out_id, "videos")
            _add_edge(edges, ext_cond_id, "context_frames", video_out_id, "transition_frames")
        else:
            video_out_id = _add_node(
                nodes, "video_output", "ltx2_latents_to_video", fps=eff_fps, is_intermediate=False, use_cache=False
            )
            _add_edge(edges, denoise_id, "video_latents", video_out_id, "video_latents")
            _add_edge(edges, denoise_id, "audio_latents", video_out_id, "audio_latents")
            _add_edge(edges, loader_id, "vae", video_out_id, "vae")
            _add_edge(edges, loader_id, "audio_vae", video_out_id, "audio_vae")
            _add_edge(edges, loader_id, "vocoder", video_out_id, "vocoder")
    else:
        raise GraphBuildError(f"Unsupported video base model '{base.value}'.")

    final_output_node_id = _attach_post_video_upscale(
        model_store,
        nodes,
        edges,
        video_node_id=video_out_id,
        post_upscale_model_key=post_upscale_model_key,
        post_upscale_scale=post_upscale_scale,
        board_id=board_id,
    )

    graph = Graph.model_validate({"id": f"mcp_video_{uuid_string()}", "nodes": nodes, "edges": edges})
    return graph, {
        "model_key": main_model.key,
        "model_name": main_model.name,
        "base_model": base.value,
        "width": eff_width,
        "height": eff_height,
        "num_frames": eff_frames,
        "fps": eff_fps,
        "steps": eff_steps,
        "seed": eff_seed,
        "output_node_id": final_output_node_id,
    }
