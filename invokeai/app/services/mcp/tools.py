"""MCP tool registry, JSON schemas, and implementations for InvokeAI."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from fastapi import HTTPException
from PIL import Image

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.extract_metadata import extract_metadata_from_image, extract_metadata_from_video
from invokeai.app.api.routers._access import (
    assert_board_read_access,
    assert_board_write_access,
    assert_image_read_access,
    assert_video_read_access,
    redact_project_ids,
)
from invokeai.app.api.routers.image_move_maintenance import assert_image_move_maintenance_inactive
from invokeai.app.api.routers.session_queue import (
    sanitize_queue_item_for_user,
)
from invokeai.app.api.routers.videos import (
    MAX_UPLOAD_METADATA_SIZE,
    MAX_UPLOAD_SIZE,
    _is_mp4_file,
    _probe_decodable_video,
    _with_media_origin,
)
from invokeai.app.invocations.baseinvocation import InvocationRegistry
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.board_access.board_access_common import BoardViewer
from invokeai.app.services.board_records.board_records_common import BoardRecordOrderBy
from invokeai.app.services.config.config_default import get_config
from invokeai.app.services.image_files.image_files_common import ImageFileNotFoundException
from invokeai.app.services.image_records.image_records_common import (
    ImageCategory,
    ImageRecordNotFoundException,
    ResourceOrigin,
    is_gallery_category,
)
from invokeai.app.services.mcp.graph_builders import (
    GraphBuildError,
    build_image_generation_graph,
    build_upscale_image_graph,
    build_upscale_video_graph,
    build_video_generation_graph,
)
from invokeai.app.services.model_records.model_records_base import UnknownModelException
from invokeai.app.services.session_queue.session_queue_common import (
    DEFAULT_QUEUE_ID,
    Batch,
    SessionQueueItem,
    SessionQueueItemNotFoundError,
)
from invokeai.app.services.shared.graph import Graph
from invokeai.app.services.shared.pagination import SQLiteDirection
from invokeai.app.services.video_files.video_files_common import VideoFileNotFoundException
from invokeai.app.services.video_records.video_records_common import VideoRecordNotFoundException
from invokeai.app.services.workflow_records.workflow_records_common import (
    WorkflowCategory,
    WorkflowNotFoundError,
    WorkflowRecordOrderBy,
)
from invokeai.app.util.ssrf import UnsafeDownloadURLException, build_guarded_session, validate_download_url
from invokeai.app.util.video_ingest import VideoIngestError, ingest_media_to_mp4, probe_media_streams
from invokeai.backend.model_manager.starter_models import STARTER_BUNDLES, STARTER_MODELS
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.version import __version__

# Poll interval when waiting for queued jobs to finish; tests may shorten this constant.
QUEUE_POLL_INTERVAL_SECONDS = 0.5
DEFAULT_WAIT_TIMEOUT_SECONDS = 600.0
MAX_WAIT_TIMEOUT_SECONDS = 3600.0
URL_FETCH_TIMEOUT: tuple[float, float] = (15.0, 60.0)
IMAGE_URL_TRANSFER_DEADLINE_SECONDS = 120.0
VIDEO_URL_TRANSFER_DEADLINE_SECONDS = 300.0
MAX_MCP_IMAGE_UPLOAD_BYTES = 45 * 1024 * 1024  # 45 MB (fits in 64 MiB JSON body cap after base64 expansion)
MAX_MCP_VIDEO_BASE64_BYTES = 45 * 1024 * 1024  # 45 MB for base64; use url or admin local_path for larger videos
MAX_MCP_VIDEO_UPLOAD_BYTES = min(MAX_UPLOAD_SIZE, 512 * 1024 * 1024)  # 512 MB for URL / local_path
MAX_INLINE_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MB cap for inline MCP image content blocks
TERMINAL_QUEUE_STATUSES = frozenset({"completed", "failed", "canceled"})


class MCPToolError(Exception):
    """Expected tool execution error surfaced cleanly as an MCP tool error result."""


@dataclass(frozen=True)
class MCPToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any], TokenData], Awaitable[list[dict[str, Any]]]]


def _json_content(payload: Any) -> dict[str, Any]:
    return {"type": "text", "text": json.dumps(payload, default=str)}


def _image_content(data: bytes, mime_type: str) -> dict[str, Any]:
    return {"type": "image", "data": base64.b64encode(data).decode("ascii"), "mimeType": mime_type}


def _require_admin(current_user: TokenData, action: str) -> None:
    if not current_user.is_admin:
        raise MCPToolError(f"Administrator privileges are required to {action}.")


def _build_download_session() -> requests.Session:
    config = get_config()
    if config.allow_private_download_urls:
        session = requests.Session()
        if config.download_proxy:
            session.proxies.update({"http": config.download_proxy, "https": config.download_proxy})
        return session
    return build_guarded_session(proxy=config.download_proxy)


def _download_url_to_bytes(url: str, max_bytes: int, deadline_seconds: float) -> bytes:
    config = get_config()
    try:
        validate_download_url(url, allow_private_urls=config.allow_private_download_urls)
    except UnsafeDownloadURLException as exc:
        raise MCPToolError(str(exc)) from exc

    buf = bytearray()
    deadline = time.monotonic() + deadline_seconds
    with _build_download_session() as session:
        try:
            with session.get(url, stream=True, timeout=URL_FETCH_TIMEOUT, allow_redirects=True) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_content(chunk_size=64 * 1024):
                    if time.monotonic() > deadline:
                        raise MCPToolError(f"Remote download exceeded transfer timeout ({deadline_seconds:.0f}s).")
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise MCPToolError(f"Remote file exceeds maximum allowed size ({max_bytes} bytes).")
        except UnsafeDownloadURLException as exc:
            raise MCPToolError(str(exc)) from exc
    return bytes(buf)


def _download_url_to_file(url: str, destination: Path, max_bytes: int, deadline_seconds: float) -> int:
    config = get_config()
    try:
        validate_download_url(url, allow_private_urls=config.allow_private_download_urls)
    except UnsafeDownloadURLException as exc:
        raise MCPToolError(str(exc)) from exc

    total = 0
    deadline = time.monotonic() + deadline_seconds
    with _build_download_session() as session:
        try:
            with session.get(url, stream=True, timeout=URL_FETCH_TIMEOUT, allow_redirects=True) as resp:
                resp.raise_for_status()
                with open(destination, "wb") as out:
                    for chunk in resp.iter_content(chunk_size=256 * 1024):
                        if time.monotonic() > deadline:
                            raise MCPToolError(f"Remote download exceeded transfer timeout ({deadline_seconds:.0f}s).")
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > max_bytes:
                            raise MCPToolError(f"Remote file exceeds maximum allowed size ({max_bytes} bytes).")
                        out.write(chunk)
        except UnsafeDownloadURLException as exc:
            raise MCPToolError(str(exc)) from exc
    return total


def _decode_base64_payload(data_str: str, max_bytes: int) -> bytes:
    # Accept optional data URI prefix (e.g. "data:image/png;base64,...").
    if "," in data_str and data_str[:64].lower().startswith("data:"):
        data_str = data_str.split(",", 1)[1]
    # Quick upper-bound check before allocating decoded bytes.
    if len(data_str) > (max_bytes * 4 // 3) + 1024:
        raise MCPToolError(f"Base64 payload exceeds maximum allowed size ({max_bytes} bytes).")
    try:
        raw = base64.b64decode(data_str, validate=True)
    except Exception as exc:
        raise MCPToolError(f"Invalid base64 data: {exc}") from exc
    if len(raw) > max_bytes:
        raise MCPToolError(f"Decoded payload exceeds maximum allowed size ({max_bytes} bytes).")
    return raw


def _serialize_queue_item(item: SessionQueueItem) -> dict[str, Any]:
    outputs: dict[str, Any] = {}
    output_images: list[str] = []
    output_videos: list[str] = []
    for node_id, result in (item.session.results or {}).items():
        dumped = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
        outputs[node_id] = dumped
        if isinstance(dumped, dict):
            img = dumped.get("image")
            if isinstance(img, dict) and isinstance(img.get("image_name"), str):
                output_images.append(img["image_name"])
            vid = dumped.get("video")
            if isinstance(vid, dict) and isinstance(vid.get("video_name"), str):
                output_videos.append(vid["video_name"])
    return {
        "item_id": item.item_id,
        "batch_id": item.batch_id,
        "session_id": item.session_id,
        "queue_id": item.queue_id,
        "status": item.status,
        "error_type": item.error_type,
        "error_message": item.error_message,
        "created_at": item.created_at,
        "started_at": item.started_at,
        "completed_at": item.completed_at,
        "output_images": output_images,
        "output_videos": output_videos,
        "results": outputs,
    }


async def _wait_for_queue_item(
    item_id: int,
    *,
    timeout_seconds: float = DEFAULT_WAIT_TIMEOUT_SECONDS,
) -> tuple[SessionQueueItem, bool]:
    """Poll until the queue item reaches a terminal state or timeout expires. Returns (item, timed_out)."""
    capped_timeout = max(1.0, min(float(timeout_seconds), MAX_WAIT_TIMEOUT_SECONDS))
    deadline = time.monotonic() + capped_timeout
    services = ApiDependencies.invoker.services
    while True:
        item = await asyncio.to_thread(services.session_queue.get_queue_item, item_id)
        if item.status in TERMINAL_QUEUE_STATUSES:
            return item, False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return item, True
        await asyncio.sleep(min(QUEUE_POLL_INTERVAL_SECONDS, remaining))


def _load_image_block(image_name: str, *, thumbnail: bool = False) -> dict[str, Any] | None:
    services = ApiDependencies.invoker.services
    try:
        path = Path(services.images.get_path(image_name, thumbnail=thumbnail))
    except ImageFileNotFoundException:
        return None
    if not path.is_file():
        return None
    raw = path.read_bytes()
    if len(raw) <= MAX_INLINE_IMAGE_BYTES:
        mime = "image/webp" if path.suffix.lower() == ".webp" else "image/png"
        return _image_content(raw, mime)
    # Fallback to thumbnail if full image exceeds inline cap.
    if not thumbnail:
        return _load_image_block(image_name, thumbnail=True)
    return None


def _load_video_thumbnail_block(video_name: str) -> dict[str, Any] | None:
    services = ApiDependencies.invoker.services
    try:
        path = Path(services.videos.get_path(video_name, thumbnail=True))
    except VideoFileNotFoundException:
        return None
    if not path.is_file():
        return None
    raw = path.read_bytes()
    if len(raw) <= MAX_INLINE_IMAGE_BYTES:
        mime = "image/webp" if path.suffix.lower() == ".webp" else "image/png"
        return _image_content(raw, mime)
    return None


async def _enqueue_and_optionally_wait(
    graph: Graph,
    current_user: TokenData,
    *,
    queue_id: str = DEFAULT_QUEUE_ID,
    wait: bool = True,
    timeout_seconds: float = DEFAULT_WAIT_TIMEOUT_SECONDS,
    origin: str = "mcp",
    extra_summary: dict[str, Any] | None = None,
    include_output_image: bool = False,
) -> list[dict[str, Any]]:
    await asyncio.to_thread(assert_image_move_maintenance_inactive)
    services = ApiDependencies.invoker.services
    batch = Batch(graph=graph, origin=origin)
    result = await services.session_queue.enqueue_batch(
        queue_id=queue_id, batch=batch, prepend=False, user_id=current_user.user_id
    )
    payload: dict[str, Any] = {
        "queue_id": result.queue_id,
        "batch_id": result.batch.batch_id,
        "item_ids": result.item_ids,
        "enqueued": result.enqueued,
        **(extra_summary or {}),
    }
    blocks: list[dict[str, Any]] = []
    if wait and result.item_ids:
        item_id = result.item_ids[0]
        item, timed_out = await _wait_for_queue_item(item_id, timeout_seconds=timeout_seconds)
        sanitized = await asyncio.to_thread(
            sanitize_queue_item_for_user, item, current_user.user_id, current_user.is_admin
        )
        serialized = _serialize_queue_item(sanitized)
        payload.update(
            {
                "item_id": serialized["item_id"],
                "status": serialized["status"],
                "timed_out": timed_out,
                "error_type": serialized["error_type"],
                "error_message": serialized["error_message"],
                "output_images": serialized["output_images"],
                "output_videos": serialized["output_videos"],
                "results": serialized["results"],
            }
        )
        if include_output_image and serialized["status"] == "completed" and serialized["output_images"]:
            out_name = serialized["output_images"][-1]
            img_block = await asyncio.to_thread(_load_image_block, out_name, thumbnail=True)
            if img_block is not None:
                blocks.append(img_block)
    blocks.insert(0, _json_content(payload))
    return blocks


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------


async def _tool_get_server_status(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    services = ApiDependencies.invoker.services
    config = get_config()
    queue_id = str(args.get("queue_id") or DEFAULT_QUEUE_ID)
    queue_status = await asyncio.to_thread(
        services.session_queue.get_queue_status,
        queue_id=queue_id,
        user_id=current_user.user_id,
        acting_user_id=current_user.user_id,
        is_admin=current_user.is_admin,
    )
    processor_status = await asyncio.to_thread(services.session_processor.get_status)
    return [
        _json_content(
            {
                "version": __version__,
                "multiuser": config.multiuser,
                "mcp_enabled": config.mcp_enabled,
                "user_id": current_user.user_id,
                "is_admin": current_user.is_admin,
                "queue": queue_status.model_dump(mode="json"),
                "processor": processor_status.model_dump(mode="json"),
            }
        )
    ]


async def _tool_list_models(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    services = ApiDependencies.invoker.services
    model_type_raw = args.get("model_type")
    base_model_raw = args.get("base_model")
    search = str(args.get("search") or "").strip().lower()

    model_type = None
    if model_type_raw:
        try:
            model_type = ModelType(model_type_raw)
        except ValueError as exc:
            raise MCPToolError(f"Unknown model_type '{model_type_raw}'.") from exc

    base_model = None
    if base_model_raw:
        try:
            base_model = BaseModelType(base_model_raw)
        except ValueError as exc:
            raise MCPToolError(f"Unknown base_model '{base_model_raw}'.") from exc

    models = await asyncio.to_thread(
        services.model_manager.store.search_by_attr,
        base_model=base_model,
        model_type=model_type,
    )
    items = []
    for m in models:
        if search and search not in m.name.lower() and search not in (m.description or "").lower():
            continue
        items.append(
            {
                "key": m.key,
                "name": m.name,
                "base": m.base.value if hasattr(m.base, "value") else str(m.base),
                "type": m.type.value if hasattr(m.type, "value") else str(m.type),
                "format": m.format.value if hasattr(m.format, "value") else str(m.format),
                "variant": str(getattr(m, "variant", "")) or None,
                "description": m.description,
            }
        )
    return [_json_content({"count": len(items), "models": items})]


async def _tool_list_starter_models(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    bundle_filter = str(args.get("bundle") or "").strip().lower()
    search = str(args.get("search") or "").strip().lower()

    if bundle_filter:
        matched_bundles = [
            {
                "name": b.name,
                "models": [
                    {
                        "name": m.name,
                        "base": m.base.value,
                        "type": m.type.value,
                        "source": m.source,
                        "description": m.description,
                    }
                    for m in b.models
                    if not search or search in m.name.lower() or search in m.description.lower()
                ],
            }
            for b in STARTER_BUNDLES.values()
            if bundle_filter in b.name.lower()
        ]
        return [_json_content({"bundles": matched_bundles})]

    models = []
    for m in STARTER_MODELS:
        if search and search not in m.name.lower() and search not in m.description.lower():
            continue
        models.append(
            {
                "name": m.name,
                "base": m.base.value,
                "type": m.type.value,
                "source": m.source,
                "description": m.description,
            }
        )
    return [_json_content({"count": len(models), "models": models})]


async def _tool_install_model(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    _require_admin(current_user, "install models")
    source = str(args.get("source") or "").strip()
    if not source:
        raise MCPToolError("`source` (URL, HuggingFace repo ID, or local path) is required.")
    inplace = bool(args.get("inplace", False))
    services = ApiDependencies.invoker.services
    job = await asyncio.to_thread(services.model_manager.install.heuristic_import, source=source, inplace=inplace)
    return [
        _json_content(
            {
                "job_id": job.id,
                "status": job.status.value if hasattr(job.status, "value") else str(job.status),
                "source": source,
            }
        )
    ]


async def _tool_upload_image(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    base64_data = args.get("base64_data")
    url = args.get("url")
    local_path = args.get("local_path")
    provided = sum(bool(x) for x in (base64_data, url, local_path))
    if provided != 1:
        raise MCPToolError("Provide exactly one of `base64_data`, `url`, or `local_path`.")

    board_id = args.get("board_id")
    is_intermediate = bool(args.get("is_intermediate", False))
    category_raw = str(args.get("image_category") or "user")
    try:
        image_category = ImageCategory(category_raw)
    except ValueError as exc:
        raise MCPToolError(
            f"Invalid image_category '{category_raw}'. Valid values: user, general, control, mask, other."
        ) from exc

    await asyncio.to_thread(assert_board_write_access, board_id, current_user)
    await asyncio.to_thread(assert_image_move_maintenance_inactive)

    if local_path:
        _require_admin(current_user, "upload images from local server paths")
        path = Path(str(local_path))

        def _read_local() -> bytes:
            if not path.is_file():
                raise MCPToolError(f"Local file not found: {path}")
            if path.stat().st_size > MAX_MCP_IMAGE_UPLOAD_BYTES:
                raise MCPToolError(f"Local file exceeds maximum size ({MAX_MCP_IMAGE_UPLOAD_BYTES} bytes).")
            return path.read_bytes()

        raw_bytes = await asyncio.to_thread(_read_local)
    elif url:
        try:
            raw_bytes = await asyncio.to_thread(
                _download_url_to_bytes, str(url), MAX_MCP_IMAGE_UPLOAD_BYTES, IMAGE_URL_TRANSFER_DEADLINE_SECONDS
            )
        except requests.RequestException as exc:
            raise MCPToolError(f"Failed to download image from URL: {exc}") from exc
    else:
        raw_bytes = await asyncio.to_thread(_decode_base64_payload, str(base64_data), MAX_MCP_IMAGE_UPLOAD_BYTES)

    def _open_image() -> Image.Image:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
        return img

    try:
        pil_image = await asyncio.to_thread(_open_image)
    except Exception as exc:
        raise MCPToolError(f"Invalid or unsupported image data: {exc}") from exc

    services = ApiDependencies.invoker.services
    extracted = await asyncio.to_thread(
        extract_metadata_from_image,
        pil_image=pil_image,
        invokeai_metadata_override=None,
        invokeai_workflow_override=None,
        invokeai_graph_override=None,
        logger=services.logger,
    )
    dto = await asyncio.to_thread(
        services.images.create,
        image=pil_image,
        image_origin=ResourceOrigin.EXTERNAL,
        image_category=image_category,
        board_id=board_id,
        metadata=extracted.invokeai_metadata,
        workflow=extracted.invokeai_workflow,
        graph=extracted.invokeai_graph,
        resolved_inputs=extracted.invokeai_resolved_inputs,
        is_intermediate=is_intermediate,
        user_id=current_user.user_id,
    )
    if not is_intermediate and is_gallery_category(image_category):
        services.events.emit_image_uploaded(dto, user_id=current_user.user_id)

    return [
        _json_content(
            {
                "image_name": dto.image_name,
                "width": dto.width,
                "height": dto.height,
                "image_url": dto.image_url,
                "thumbnail_url": dto.thumbnail_url,
                "board_id": dto.board_id,
                "image_category": dto.image_category.value,
            }
        )
    ]


async def _tool_upload_video(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    base64_data = args.get("base64_data")
    url = args.get("url")
    local_path = args.get("local_path")
    provided = sum(bool(x) for x in (base64_data, url, local_path))
    if provided != 1:
        raise MCPToolError("Provide exactly one of `base64_data`, `url`, or `local_path`.")

    board_id = args.get("board_id")
    is_intermediate = bool(args.get("is_intermediate", False))
    filename = str(args.get("filename") or "")
    await asyncio.to_thread(assert_board_write_access, board_id, current_user)

    suffix = Path(filename).suffix if filename else ".mp4"
    if not suffix or len(suffix) > 10:
        suffix = ".mp4"

    tmp = tempfile.NamedTemporaryFile(prefix="invokeai_mcp_video_", suffix=suffix, delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()

    try:
        if local_path:
            _require_admin(current_user, "upload videos from local server paths")
            src = Path(str(local_path))

            def _copy_local() -> None:
                if not src.is_file():
                    raise MCPToolError(f"Local file not found: {src}")
                if src.stat().st_size > MAX_MCP_VIDEO_UPLOAD_BYTES:
                    raise MCPToolError(f"Local file exceeds maximum size ({MAX_MCP_VIDEO_UPLOAD_BYTES} bytes).")
                with open(src, "rb") as fin, open(tmp_path, "wb") as fout:
                    while chunk := fin.read(256 * 1024):
                        fout.write(chunk)

            await asyncio.to_thread(_copy_local)
        elif url:
            try:
                await asyncio.to_thread(
                    _download_url_to_file,
                    str(url),
                    tmp_path,
                    MAX_MCP_VIDEO_UPLOAD_BYTES,
                    VIDEO_URL_TRANSFER_DEADLINE_SECONDS,
                )
            except requests.RequestException as exc:
                raise MCPToolError(f"Failed to download video from URL: {exc}") from exc
        else:
            raw_bytes = await asyncio.to_thread(_decode_base64_payload, str(base64_data), MAX_MCP_VIDEO_BASE64_BYTES)
            await asyncio.to_thread(tmp_path.write_bytes, raw_bytes)

        services = ApiDependencies.invoker.services
        extracted = await asyncio.to_thread(extract_metadata_from_video, tmp_path, None, None, None, services.logger)
        metadata = extracted.invokeai_metadata
        if metadata is not None and len(metadata.encode("utf-8")) > MAX_UPLOAD_METADATA_SIZE:
            metadata = None

        needs_ingest = True
        if await asyncio.to_thread(_is_mp4_file, tmp_path):
            try:
                probe = await asyncio.to_thread(probe_media_streams, tmp_path)
                needs_ingest = probe.video_codec != "h264" or probe.audio_codec not in (None, "aac")
            except VideoIngestError as exc:
                raise MCPToolError(f"Unsupported or unreadable video file: {exc}") from exc

        if needs_ingest:
            converted = tempfile.NamedTemporaryFile(prefix="invokeai_mcp_ingest_", suffix=".mp4", delete=False)
            converted_path = Path(converted.name)
            converted.close()
            try:
                action = await asyncio.to_thread(
                    ingest_media_to_mp4, tmp_path, converted_path, max_output_bytes=MAX_MCP_VIDEO_UPLOAD_BYTES
                )
                await asyncio.to_thread(os.replace, converted_path, tmp_path)
            except VideoIngestError as exc:
                raise MCPToolError(f"Video ingest/conversion failed: {exc}") from exc
            finally:
                converted_path.unlink(missing_ok=True)
            if action == "audio_wrap":
                metadata = _with_media_origin(metadata, "audio_upload")

        try:
            (width, height, duration, fps), first_frame = await asyncio.to_thread(_probe_decodable_video, tmp_path)
        except Exception as exc:
            raise MCPToolError(f"Failed to probe video: {exc}") from exc

        dto = await asyncio.to_thread(
            services.videos.create,
            source_path=tmp_path,
            width=width,
            height=height,
            duration=duration,
            fps=fps,
            first_frame=first_frame,
            video_origin=ResourceOrigin.EXTERNAL,
            video_category=ImageCategory.USER,
            board_id=board_id,
            metadata=metadata,
            workflow=extracted.invokeai_workflow,
            graph=extracted.invokeai_graph,
            is_intermediate=is_intermediate,
            user_id=current_user.user_id,
        )
        if not is_intermediate:
            services.events.emit_video_uploaded(dto, user_id=current_user.user_id)

        return [
            _json_content(
                {
                    "video_name": dto.video_name,
                    "width": dto.width,
                    "height": dto.height,
                    "duration": dto.duration,
                    "fps": dto.fps,
                    "video_url": dto.video_url,
                    "thumbnail_url": dto.thumbnail_url,
                    "board_id": dto.board_id,
                }
            )
        ]
    finally:
        tmp_path.unlink(missing_ok=True)


async def _tool_list_images(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    board_id = args.get("board_id")
    if board_id and board_id != "none":
        await asyncio.to_thread(assert_board_read_access, board_id, current_user)
    limit = max(1, min(int(args.get("limit", 20)), 100))
    offset = max(0, int(args.get("offset", 0)))
    is_intermediate = args.get("is_intermediate", False)
    search_term = args.get("search")

    services = ApiDependencies.invoker.services
    page = await asyncio.to_thread(
        services.images.get_many,
        offset=offset,
        limit=limit,
        board_id=board_id,
        is_intermediate=is_intermediate,
        search_term=search_term,
        user_id=current_user.user_id,
        is_admin=current_user.is_admin,
    )
    await asyncio.to_thread(redact_project_ids, page.items, current_user)
    return [
        _json_content(
            {
                "total": page.total,
                "offset": page.offset,
                "limit": page.limit,
                "items": [item.model_dump(mode="json") for item in page.items],
            }
        )
    ]


async def _tool_get_image(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    image_name = str(args.get("image_name") or "").strip()
    if not image_name:
        raise MCPToolError("`image_name` is required.")
    include_image_data = bool(args.get("include_image_data", True))
    thumbnail = bool(args.get("thumbnail", False))

    await asyncio.to_thread(assert_image_read_access, image_name, current_user)
    services = ApiDependencies.invoker.services
    try:
        dto = await asyncio.to_thread(services.images.get_dto, image_name)
    except ImageRecordNotFoundException as exc:
        raise MCPToolError(f"Image '{image_name}' not found.") from exc
    await asyncio.to_thread(redact_project_ids, [dto], current_user)

    blocks: list[dict[str, Any]] = [_json_content(dto.model_dump(mode="json"))]
    if include_image_data:
        img_block = await asyncio.to_thread(_load_image_block, image_name, thumbnail=thumbnail)
        if img_block is not None:
            blocks.append(img_block)
    return blocks


async def _tool_list_videos(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    board_id = args.get("board_id")
    if board_id and board_id != "none":
        await asyncio.to_thread(assert_board_read_access, board_id, current_user)
    limit = max(1, min(int(args.get("limit", 20)), 100))
    offset = max(0, int(args.get("offset", 0)))
    is_intermediate = args.get("is_intermediate", False)
    search_term = args.get("search")

    services = ApiDependencies.invoker.services
    page = await asyncio.to_thread(
        services.videos.get_many,
        offset=offset,
        limit=limit,
        board_id=board_id,
        is_intermediate=is_intermediate,
        search_term=search_term,
        user_id=current_user.user_id,
        is_admin=current_user.is_admin,
    )
    await asyncio.to_thread(redact_project_ids, page.items, current_user)
    return [
        _json_content(
            {
                "total": page.total,
                "offset": page.offset,
                "limit": page.limit,
                "items": [item.model_dump(mode="json") for item in page.items],
            }
        )
    ]


async def _tool_get_video(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    video_name = str(args.get("video_name") or "").strip()
    if not video_name:
        raise MCPToolError("`video_name` is required.")
    include_thumbnail = bool(args.get("include_thumbnail", True))

    await asyncio.to_thread(assert_video_read_access, video_name, current_user)
    services = ApiDependencies.invoker.services
    try:
        dto = await asyncio.to_thread(services.videos.get_dto, video_name)
    except VideoRecordNotFoundException as exc:
        raise MCPToolError(f"Video '{video_name}' not found.") from exc
    await asyncio.to_thread(redact_project_ids, [dto], current_user)

    blocks: list[dict[str, Any]] = [_json_content(dto.model_dump(mode="json"))]
    if include_thumbnail:
        thumb_block = await asyncio.to_thread(_load_video_thumbnail_block, video_name)
        if thumb_block is not None:
            blocks.append(thumb_block)
    return blocks


async def _tool_list_boards(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    limit = max(1, min(int(args.get("limit", 50)), 200))
    offset = max(0, int(args.get("offset", 0)))
    include_archived = bool(args.get("include_archived", False))
    services = ApiDependencies.invoker.services
    page = await asyncio.to_thread(
        services.boards.get_many,
        user_id=current_user.user_id,
        is_admin=current_user.is_admin,
        order_by=BoardRecordOrderBy.CreatedAt,
        direction=SQLiteDirection.Descending,
        offset=offset,
        limit=limit,
        include_archived=include_archived,
    )
    return [
        _json_content(
            {
                "total": page.total,
                "offset": page.offset,
                "limit": page.limit,
                "items": [b.model_dump(mode="json") for b in page.items],
            }
        )
    ]


async def _tool_create_board(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    board_name = str(args.get("board_name") or "").strip()
    if not board_name:
        raise MCPToolError("`board_name` is required.")
    services = ApiDependencies.invoker.services
    viewer = BoardViewer(user_id=current_user.user_id, is_admin=current_user.is_admin)
    dto = await asyncio.to_thread(
        services.boards.create,
        board_name=board_name,
        user_id=current_user.user_id,
        viewer=viewer,
    )
    return [_json_content(dto.model_dump(mode="json"))]


async def _tool_generate_image(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    prompt = str(args.get("prompt") or "")
    board_id = args.get("board_id")
    init_image_name = args.get("init_image_name")
    if board_id:
        await asyncio.to_thread(assert_board_write_access, board_id, current_user)
    if init_image_name:
        await asyncio.to_thread(assert_image_read_access, str(init_image_name), current_user)

    services = ApiDependencies.invoker.services
    try:
        graph, summary = await asyncio.to_thread(
            build_image_generation_graph,
            services.model_manager.store,
            prompt=prompt,
            negative_prompt=str(args.get("negative_prompt") or ""),
            model_key=args.get("model_key"),
            model_name=args.get("model_name"),
            width=args.get("width"),
            height=args.get("height"),
            steps=args.get("steps"),
            cfg_scale=args.get("cfg_scale"),
            guidance=args.get("guidance"),
            scheduler=str(args.get("scheduler") or "euler"),
            seed=args.get("seed"),
            init_image_name=init_image_name,
            denoising_strength=float(args.get("denoising_strength", 0.75)),
            loras=args.get("loras"),
            adetailer=args.get("adetailer"),
            board_id=board_id,
            t5_encoder_key=args.get("t5_encoder_key"),
            clip_embed_key=args.get("clip_embed_key"),
            vae_key=args.get("vae_key"),
        )
    except GraphBuildError as exc:
        raise MCPToolError(str(exc)) from exc

    return await _enqueue_and_optionally_wait(
        graph,
        current_user,
        wait=bool(args.get("wait", True)),
        timeout_seconds=float(args.get("timeout_seconds", DEFAULT_WAIT_TIMEOUT_SECONDS)),
        extra_summary=summary,
        include_output_image=bool(args.get("include_image_data", True)),
    )


async def _tool_upscale_image(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    image_name = str(args.get("image_name") or "").strip()
    if not image_name:
        raise MCPToolError("`image_name` is required.")
    board_id = args.get("board_id")
    await asyncio.to_thread(assert_image_read_access, image_name, current_user)
    if board_id:
        await asyncio.to_thread(assert_board_write_access, board_id, current_user)

    services = ApiDependencies.invoker.services
    try:
        graph, summary = await asyncio.to_thread(
            build_upscale_image_graph,
            services.model_manager.store,
            image_name=image_name,
            upscale_model_key=args.get("upscale_model_key"),
            scale=args.get("scale"),
            tile_size=int(args.get("tile_size", 512)),
            board_id=board_id,
        )
    except GraphBuildError as exc:
        raise MCPToolError(str(exc)) from exc

    return await _enqueue_and_optionally_wait(
        graph,
        current_user,
        wait=bool(args.get("wait", True)),
        timeout_seconds=float(args.get("timeout_seconds", DEFAULT_WAIT_TIMEOUT_SECONDS)),
        extra_summary=summary,
        include_output_image=bool(args.get("include_image_data", True)),
    )


async def _tool_generate_video(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    prompt = str(args.get("prompt") or "")
    board_id = args.get("board_id")
    first_frame = args.get("first_frame_image_name")
    last_frame = args.get("last_frame_image_name")
    source_video = args.get("source_video_name")

    if board_id:
        await asyncio.to_thread(assert_board_write_access, board_id, current_user)
    if first_frame:
        await asyncio.to_thread(assert_image_read_access, str(first_frame), current_user)
    if last_frame:
        await asyncio.to_thread(assert_image_read_access, str(last_frame), current_user)
    if source_video:
        await asyncio.to_thread(assert_video_read_access, str(source_video), current_user)

    services = ApiDependencies.invoker.services
    try:
        graph, summary = await asyncio.to_thread(
            build_video_generation_graph,
            services.model_manager.store,
            prompt=prompt,
            negative_prompt=str(args.get("negative_prompt") or ""),
            model_key=args.get("model_key"),
            model_name=args.get("model_name"),
            first_frame_image_name=first_frame,
            last_frame_image_name=last_frame,
            source_video_name=source_video,
            width=args.get("width"),
            height=args.get("height"),
            num_frames=args.get("num_frames"),
            fps=args.get("fps"),
            steps=args.get("steps"),
            cfg_scale=args.get("cfg_scale"),
            seed=args.get("seed"),
            loras=args.get("loras"),
            board_id=board_id,
            post_upscale_model_key=args.get("post_upscale_model_key"),
            post_upscale_scale=float(args.get("post_upscale_scale", 2.0)),
        )
    except GraphBuildError as exc:
        raise MCPToolError(str(exc)) from exc

    return await _enqueue_and_optionally_wait(
        graph,
        current_user,
        wait=bool(args.get("wait", True)),
        timeout_seconds=float(args.get("timeout_seconds", DEFAULT_WAIT_TIMEOUT_SECONDS)),
        extra_summary=summary,
        include_output_image=False,
    )


async def _tool_upscale_video(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    video_name = str(args.get("video_name") or "").strip()
    if not video_name:
        raise MCPToolError("`video_name` is required.")
    board_id = args.get("board_id")
    await asyncio.to_thread(assert_video_read_access, video_name, current_user)
    if board_id:
        await asyncio.to_thread(assert_board_write_access, board_id, current_user)

    services = ApiDependencies.invoker.services
    try:
        graph, summary = await asyncio.to_thread(
            build_upscale_video_graph,
            services.model_manager.store,
            video_name=video_name,
            upscale_model_key=args.get("upscale_model_key"),
            scale=float(args.get("scale", 2.0)),
            tile_size=int(args.get("tile_size", 512)),
            board_id=board_id,
        )
    except GraphBuildError as exc:
        raise MCPToolError(str(exc)) from exc

    return await _enqueue_and_optionally_wait(
        graph,
        current_user,
        wait=bool(args.get("wait", True)),
        timeout_seconds=float(args.get("timeout_seconds", DEFAULT_WAIT_TIMEOUT_SECONDS)),
        extra_summary=summary,
        include_output_image=False,
    )


async def _tool_list_workflows(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    services = ApiDependencies.invoker.services
    page_num = max(0, int(args.get("page", 0)))
    per_page = max(1, min(int(args.get("per_page", 25)), 100))
    query = args.get("query")
    categories_raw = args.get("categories")
    categories = None
    if categories_raw:
        try:
            categories = [WorkflowCategory(c) for c in categories_raw]
        except ValueError as exc:
            raise MCPToolError(f"Invalid workflow category: {exc}") from exc

    config = services.configuration
    user_id = None if (not config.multiuser or current_user.is_admin) else current_user.user_id
    result = await asyncio.to_thread(
        services.workflow_records.get_many,
        order_by=WorkflowRecordOrderBy.Name,
        direction=SQLiteDirection.Ascending,
        categories=categories,
        page=page_num,
        per_page=per_page,
        query=query,
        tags=None,
        has_been_opened=None,
        user_id=user_id,
    )
    return [_json_content(result.model_dump(mode="json"))]


async def _tool_get_workflow(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    workflow_id = str(args.get("workflow_id") or "").strip()
    if not workflow_id:
        raise MCPToolError("`workflow_id` is required.")
    services = ApiDependencies.invoker.services
    try:
        record = await asyncio.to_thread(services.workflow_records.get, workflow_id)
    except WorkflowNotFoundError as exc:
        raise MCPToolError(f"Workflow '{workflow_id}' not found.") from exc

    if services.configuration.multiuser:
        is_default = record.workflow.meta.category is WorkflowCategory.Default
        is_owner = record.user_id == current_user.user_id
        if not (is_default or is_owner or record.is_public or current_user.is_admin):
            raise MCPToolError("Not authorized to access this workflow.")
    return [_json_content(record.model_dump(mode="json"))]


async def _tool_list_invocation_types(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    search = str(args.get("search") or "").strip().lower()
    category_filter = str(args.get("category") or "").strip().lower()

    def _collect() -> list[dict[str, Any]]:
        out = []
        for cls in InvocationRegistry.get_invocation_classes():
            inv_type = cls.get_type()
            meta = getattr(cls, "UIConfig", None)
            title = getattr(meta, "title", None) or inv_type
            category = getattr(meta, "category", None) or ""
            description = (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else ""
            if category_filter and category.lower() != category_filter:
                continue
            if (
                search
                and search not in inv_type.lower()
                and search not in title.lower()
                and search not in description.lower()
            ):
                continue
            out.append({"type": inv_type, "title": title, "category": category, "description": description})
        out.sort(key=lambda item: item["type"])
        return out

    items = await asyncio.to_thread(_collect)
    return [_json_content({"count": len(items), "invocations": items})]


async def _tool_get_invocation_schema(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    inv_type = str(args.get("invocation_type") or "").strip()
    if not inv_type:
        raise MCPToolError("`invocation_type` is required.")

    def _lookup() -> dict[str, Any]:
        cls = InvocationRegistry.get_invocation_for_type(inv_type)
        if cls is None:
            raise MCPToolError(
                f"Unknown invocation type '{inv_type}'. Call `list_invocation_types` to discover available nodes."
            )
        return cls.model_json_schema()

    schema = await asyncio.to_thread(_lookup)
    return [_json_content({"invocation_type": inv_type, "schema": schema})]


async def _tool_enqueue_graph(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    raw_graph = args.get("graph")
    if not isinstance(raw_graph, dict):
        raise MCPToolError("`graph` must be a JSON object matching the InvokeAI Graph schema.")
    try:
        graph = Graph.model_validate(raw_graph)
    except Exception as exc:
        raise MCPToolError(f"Invalid graph: {exc}") from exc

    # Verify board write access if any node in the graph targets a board.
    for node in graph.nodes.values():
        board = getattr(node, "board", None)
        board_id = getattr(board, "board_id", None) if board is not None else None
        if board_id:
            await asyncio.to_thread(assert_board_write_access, board_id, current_user)

    return await _enqueue_and_optionally_wait(
        graph,
        current_user,
        queue_id=str(args.get("queue_id") or DEFAULT_QUEUE_ID),
        wait=bool(args.get("wait", True)),
        timeout_seconds=float(args.get("timeout_seconds", DEFAULT_WAIT_TIMEOUT_SECONDS)),
    )


async def _tool_get_queue_item(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    item_id = args.get("item_id")
    if item_id is None:
        raise MCPToolError("`item_id` is required.")
    services = ApiDependencies.invoker.services
    try:
        item = await asyncio.to_thread(services.session_queue.get_queue_item, int(item_id))
    except SessionQueueItemNotFoundError as exc:
        raise MCPToolError(f"Queue item {item_id} not found.") from exc
    if not current_user.is_admin and item.user_id != current_user.user_id:
        raise MCPToolError(f"Not authorized to access queue item {item_id}.")
    sanitized = await asyncio.to_thread(sanitize_queue_item_for_user, item, current_user.user_id, current_user.is_admin)
    return [_json_content(_serialize_queue_item(sanitized))]


async def _tool_list_queue_items(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    queue_id = str(args.get("queue_id") or DEFAULT_QUEUE_ID)
    limit = max(1, min(int(args.get("limit", 20)), 100))
    status_filter = args.get("status")
    services = ApiDependencies.invoker.services
    page = await asyncio.to_thread(
        services.session_queue.list_queue_items,
        queue_id=queue_id,
        limit=limit,
        priority=0,
        status=status_filter,
    )
    items = []
    for item in page.items:
        if not current_user.is_admin and item.user_id != current_user.user_id:
            continue
        sanitized = await asyncio.to_thread(
            sanitize_queue_item_for_user, item, current_user.user_id, current_user.is_admin
        )
        items.append(_serialize_queue_item(sanitized))
    return [_json_content({"queue_id": queue_id, "count": len(items), "items": items})]


async def _tool_cancel_queue_item(args: dict[str, Any], current_user: TokenData) -> list[dict[str, Any]]:
    item_id = args.get("item_id")
    if item_id is None:
        raise MCPToolError("`item_id` is required.")
    services = ApiDependencies.invoker.services
    try:
        item = await asyncio.to_thread(services.session_queue.get_queue_item, int(item_id))
    except SessionQueueItemNotFoundError as exc:
        raise MCPToolError(f"Queue item {item_id} not found.") from exc
    if not current_user.is_admin and item.user_id != current_user.user_id:
        raise MCPToolError(f"Not authorized to cancel queue item {item_id}.")
    canceled = await asyncio.to_thread(services.session_queue.cancel_queue_item, int(item_id))
    return [_json_content(_serialize_queue_item(canceled))]


# ---------------------------------------------------------------------------
# Tool registry & schemas
# ---------------------------------------------------------------------------

_LORA_ENTRY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "model_key": {"type": "string", "description": "Installed LoRA model key."},
        "model_name": {"type": "string", "description": "Installed LoRA model name (if model_key omitted)."},
        "weight": {"type": "number", "default": 0.75, "description": "LoRA weight."},
    },
}

_ADETAILER_PASS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "detector": {"type": "string", "enum": ["face", "hand"], "default": "face"},
        "confidence": {"type": "number", "default": 0.3, "minimum": 0, "maximum": 1},
        "max_detections": {"type": "integer", "default": 2, "minimum": 1, "maximum": 32},
        "padding_px": {"type": "integer", "default": 32, "minimum": 0, "maximum": 512},
        "resolution": {"type": "integer", "default": 768, "minimum": 256, "maximum": 1536},
        "strength": {"type": "number", "default": 0.4, "minimum": 0.01, "maximum": 1.0},
        "prompt": {"type": "string", "description": "Optional override prompt for this detailer pass."},
        "steps": {"type": "integer", "minimum": 1},
    },
}

TOOL_SPECS: tuple[MCPToolSpec, ...] = (
    MCPToolSpec(
        name="get_server_status",
        description="Get InvokeAI server version, multiuser flag, session queue status, and processor status.",
        input_schema={
            "type": "object",
            "properties": {
                "queue_id": {"type": "string", "default": DEFAULT_QUEUE_ID, "description": "Queue ID to inspect."},
            },
        },
        handler=_tool_get_server_status,
    ),
    MCPToolSpec(
        name="list_models",
        description="List installed models in InvokeAI, optionally filtered by model_type, base_model, or search text.",
        input_schema={
            "type": "object",
            "properties": {
                "model_type": {
                    "type": "string",
                    "description": "e.g. main, lora, vae, spandrel_image_to_image, t5_encoder",
                },
                "base_model": {"type": "string", "description": "e.g. sd-1, sdxl, flux, wan, minimax-h3, ltx-2"},
                "search": {"type": "string", "description": "Case-insensitive substring filter on name/description."},
            },
        },
        handler=_tool_list_models,
    ),
    MCPToolSpec(
        name="list_starter_models",
        description="List built-in InvokeAI starter models and bundles available for installation.",
        input_schema={
            "type": "object",
            "properties": {
                "bundle": {"type": "string", "description": "Optional starter bundle name filter."},
                "search": {"type": "string", "description": "Optional substring filter on name/description."},
            },
        },
        handler=_tool_list_starter_models,
    ),
    MCPToolSpec(
        name="install_model",
        description="Install a model from a URL, HuggingFace repo ID, or local path (admin-only).",
        input_schema={
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "HTTP(S) URL, HuggingFace repo ID, or local path."},
                "inplace": {
                    "type": "boolean",
                    "default": False,
                    "description": "Register local path in-place without copying.",
                },
            },
            "required": ["source"],
        },
        handler=_tool_install_model,
    ),
    MCPToolSpec(
        name="upload_image",
        description="Upload a reference/input image to InvokeAI from base64 data, an HTTP(S) URL, or an admin-only local path.",
        input_schema={
            "type": "object",
            "properties": {
                "base64_data": {
                    "type": "string",
                    "description": "Base64-encoded image bytes (optional data URI prefix).",
                },
                "url": {"type": "string", "description": "HTTP or HTTPS URL of the image to fetch."},
                "local_path": {"type": "string", "description": "Server-local file path (admin-only)."},
                "filename": {"type": "string", "description": "Optional original filename hint."},
                "board_id": {"type": "string", "description": "Optional board ID to add the uploaded image to."},
                "image_category": {
                    "type": "string",
                    "enum": ["user", "general", "control", "mask", "other"],
                    "default": "user",
                },
                "is_intermediate": {"type": "boolean", "default": False},
            },
        },
        handler=_tool_upload_image,
    ),
    MCPToolSpec(
        name="upload_video",
        description="Upload a reference/source video to InvokeAI from base64 data, an HTTP(S) URL, or an admin-only local path.",
        input_schema={
            "type": "object",
            "properties": {
                "base64_data": {
                    "type": "string",
                    "description": "Base64-encoded video bytes (up to 45 MB decoded; use `url` or admin `local_path` for larger videos).",
                },
                "url": {"type": "string", "description": "HTTP or HTTPS URL of the video to fetch."},
                "local_path": {"type": "string", "description": "Server-local file path (admin-only)."},
                "filename": {"type": "string", "description": "Optional filename hint (e.g. clip.mp4)."},
                "board_id": {"type": "string", "description": "Optional board ID to add the uploaded video to."},
                "is_intermediate": {"type": "boolean", "default": False},
            },
        },
        handler=_tool_upload_video,
    ),
    MCPToolSpec(
        name="list_images",
        description="List gallery images accessible to the current user.",
        input_schema={
            "type": "object",
            "properties": {
                "board_id": {
                    "type": "string",
                    "description": "Optional board ID filter (or 'none' for uncategorized).",
                },
                "search": {"type": "string", "description": "Optional metadata/prompt search term."},
                "is_intermediate": {"type": "boolean", "default": False},
                "offset": {"type": "integer", "default": 0, "minimum": 0},
                "limit": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100},
            },
        },
        handler=_tool_list_images,
    ),
    MCPToolSpec(
        name="get_image",
        description="Get metadata for an image and optionally return the image itself as an inline MCP image content block.",
        input_schema={
            "type": "object",
            "properties": {
                "image_name": {"type": "string", "description": "Image filename/ID in InvokeAI."},
                "include_image_data": {"type": "boolean", "default": True},
                "thumbnail": {
                    "type": "boolean",
                    "default": False,
                    "description": "Return smaller thumbnail instead of full image.",
                },
            },
            "required": ["image_name"],
        },
        handler=_tool_get_image,
    ),
    MCPToolSpec(
        name="list_videos",
        description="List gallery videos accessible to the current user.",
        input_schema={
            "type": "object",
            "properties": {
                "board_id": {"type": "string", "description": "Optional board ID filter."},
                "search": {"type": "string", "description": "Optional search term."},
                "is_intermediate": {"type": "boolean", "default": False},
                "offset": {"type": "integer", "default": 0, "minimum": 0},
                "limit": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100},
            },
        },
        handler=_tool_list_videos,
    ),
    MCPToolSpec(
        name="get_video",
        description="Get metadata and download URL for a video, with optional thumbnail preview image.",
        input_schema={
            "type": "object",
            "properties": {
                "video_name": {"type": "string", "description": "Video filename/ID in InvokeAI."},
                "include_thumbnail": {"type": "boolean", "default": True},
            },
            "required": ["video_name"],
        },
        handler=_tool_get_video,
    ),
    MCPToolSpec(
        name="list_boards",
        description="List gallery boards visible to the current user.",
        input_schema={
            "type": "object",
            "properties": {
                "include_archived": {"type": "boolean", "default": False},
                "offset": {"type": "integer", "default": 0, "minimum": 0},
                "limit": {"type": "integer", "default": 50, "minimum": 1, "maximum": 200},
            },
        },
        handler=_tool_list_boards,
    ),
    MCPToolSpec(
        name="create_board",
        description="Create a new gallery board owned by the current user.",
        input_schema={
            "type": "object",
            "properties": {
                "board_name": {"type": "string", "description": "Name of the board to create."},
            },
            "required": ["board_name"],
        },
        handler=_tool_create_board,
    ),
    MCPToolSpec(
        name="generate_image",
        description=(
            "Generate an image using SD 1.5, SDXL, or FLUX (supports txt2img, img2img, LoRAs, and ADetailer face/hand "
            "refinement passes). Auto-resolves installed models and FLUX companion encoders."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Positive text prompt."},
                "negative_prompt": {"type": "string", "default": ""},
                "model_key": {"type": "string", "description": "Installed main model key."},
                "model_name": {"type": "string", "description": "Installed main model name (if model_key omitted)."},
                "width": {"type": "integer", "description": "Image width (multiple of 8, or 16 for FLUX)."},
                "height": {"type": "integer", "description": "Image height (multiple of 8, or 16 for FLUX)."},
                "steps": {"type": "integer", "minimum": 1},
                "cfg_scale": {"type": "number", "description": "CFG scale (SD 1.5 / SDXL)."},
                "guidance": {"type": "number", "description": "Guidance scale (FLUX dev)."},
                "scheduler": {"type": "string", "default": "euler"},
                "seed": {"type": "integer", "minimum": 0},
                "init_image_name": {"type": "string", "description": "Optional input image name for img2img."},
                "denoising_strength": {"type": "number", "default": 0.75, "minimum": 0.01, "maximum": 1.0},
                "loras": {"type": "array", "items": _LORA_ENTRY_SCHEMA},
                "adetailer": {"type": "array", "items": _ADETAILER_PASS_SCHEMA, "maxItems": 3},
                "board_id": {"type": "string"},
                "t5_encoder_key": {"type": "string", "description": "Optional explicit T5 encoder key for FLUX."},
                "clip_embed_key": {"type": "string", "description": "Optional explicit CLIP-L encoder key for FLUX."},
                "vae_key": {"type": "string", "description": "Optional explicit VAE key for FLUX."},
                "wait": {"type": "boolean", "default": True, "description": "Wait for generation to finish."},
                "timeout_seconds": {"type": "number", "default": DEFAULT_WAIT_TIMEOUT_SECONDS},
                "include_image_data": {"type": "boolean", "default": True},
            },
            "required": ["prompt"],
        },
        handler=_tool_generate_image,
    ),
    MCPToolSpec(
        name="upscale_image",
        description="Upscale an image using an installed Spandrel image-to-image upscaler model.",
        input_schema={
            "type": "object",
            "properties": {
                "image_name": {"type": "string", "description": "Source image name in InvokeAI."},
                "upscale_model_key": {
                    "type": "string",
                    "description": "Spandrel model key (auto-picks first if omitted).",
                },
                "scale": {"type": "number", "description": "Optional target scale factor (uses autoscale when set)."},
                "tile_size": {"type": "integer", "default": 512, "minimum": 0},
                "board_id": {"type": "string"},
                "wait": {"type": "boolean", "default": True},
                "timeout_seconds": {"type": "number", "default": DEFAULT_WAIT_TIMEOUT_SECONDS},
                "include_image_data": {"type": "boolean", "default": True},
            },
            "required": ["image_name"],
        },
        handler=_tool_upscale_image,
    ),
    MCPToolSpec(
        name="generate_video",
        description=(
            "Generate or extend a video using Wan 2.2, MiniMax H3, or LTX-2 (supports text-to-video, image-to-video "
            "with first/last frames, video extension, LoRAs, and optional post-upscaling)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Positive text prompt."},
                "negative_prompt": {"type": "string", "default": ""},
                "model_key": {"type": "string", "description": "Installed video main model key."},
                "model_name": {"type": "string", "description": "Installed video main model name."},
                "first_frame_image_name": {"type": "string", "description": "Optional first frame image name (I2V)."},
                "last_frame_image_name": {"type": "string", "description": "Optional last frame image name."},
                "source_video_name": {"type": "string", "description": "Optional source video name to extend."},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "num_frames": {"type": "integer"},
                "fps": {"type": "integer"},
                "steps": {"type": "integer", "minimum": 1},
                "cfg_scale": {"type": "number"},
                "seed": {"type": "integer", "minimum": 0},
                "loras": {"type": "array", "items": _LORA_ENTRY_SCHEMA},
                "board_id": {"type": "string"},
                "post_upscale_model_key": {
                    "type": "string",
                    "description": "Optional Spandrel upscaler key to upscale output.",
                },
                "post_upscale_scale": {"type": "number", "default": 2.0, "minimum": 1.5, "maximum": 4.0},
                "wait": {"type": "boolean", "default": True},
                "timeout_seconds": {"type": "number", "default": DEFAULT_WAIT_TIMEOUT_SECONDS},
            },
            "required": ["prompt"],
        },
        handler=_tool_generate_video,
    ),
    MCPToolSpec(
        name="upscale_video",
        description="Upscale a video frame-by-frame using a Spandrel upscaler model while preserving audio.",
        input_schema={
            "type": "object",
            "properties": {
                "video_name": {"type": "string", "description": "Source video name in InvokeAI."},
                "upscale_model_key": {
                    "type": "string",
                    "description": "Spandrel model key (auto-picks first if omitted).",
                },
                "scale": {"type": "number", "default": 2.0, "minimum": 1.5, "maximum": 4.0},
                "tile_size": {"type": "integer", "default": 512, "minimum": 64, "maximum": 1024},
                "board_id": {"type": "string"},
                "wait": {"type": "boolean", "default": True},
                "timeout_seconds": {"type": "number", "default": DEFAULT_WAIT_TIMEOUT_SECONDS},
            },
            "required": ["video_name"],
        },
        handler=_tool_upscale_video,
    ),
    MCPToolSpec(
        name="list_workflows",
        description="List saved and bundled workflows accessible to the current user.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional search query."},
                "categories": {"type": "array", "items": {"type": "string", "enum": ["user", "default"]}},
                "page": {"type": "integer", "default": 0, "minimum": 0},
                "per_page": {"type": "integer", "default": 25, "minimum": 1, "maximum": 100},
            },
        },
        handler=_tool_list_workflows,
    ),
    MCPToolSpec(
        name="get_workflow",
        description="Get a full workflow definition by workflow_id.",
        input_schema={
            "type": "object",
            "properties": {
                "workflow_id": {"type": "string"},
            },
            "required": ["workflow_id"],
        },
        handler=_tool_get_workflow,
    ),
    MCPToolSpec(
        name="list_invocation_types",
        description="List registered InvokeAI graph invocation node types, optionally filtered by search or category.",
        input_schema={
            "type": "object",
            "properties": {
                "search": {"type": "string"},
                "category": {"type": "string"},
            },
        },
        handler=_tool_list_invocation_types,
    ),
    MCPToolSpec(
        name="get_invocation_schema",
        description="Get the Pydantic JSON Schema for any registered invocation type to construct custom graphs.",
        input_schema={
            "type": "object",
            "properties": {
                "invocation_type": {
                    "type": "string",
                    "description": "Exact invocation type name (e.g. 'flux_denoise').",
                },
            },
            "required": ["invocation_type"],
        },
        handler=_tool_get_invocation_schema,
    ),
    MCPToolSpec(
        name="enqueue_graph",
        description="Enqueue an arbitrary InvokeAI Graph JSON object for execution and optionally wait for completion.",
        input_schema={
            "type": "object",
            "properties": {
                "graph": {"type": "object", "description": "InvokeAI Graph object with `nodes` and `edges`."},
                "queue_id": {"type": "string", "default": DEFAULT_QUEUE_ID},
                "wait": {"type": "boolean", "default": True},
                "timeout_seconds": {"type": "number", "default": DEFAULT_WAIT_TIMEOUT_SECONDS},
            },
            "required": ["graph"],
        },
        handler=_tool_enqueue_graph,
    ),
    MCPToolSpec(
        name="get_queue_item",
        description="Get status, errors, and output image/video names for a queue item.",
        input_schema={
            "type": "object",
            "properties": {
                "item_id": {"type": "integer"},
            },
            "required": ["item_id"],
        },
        handler=_tool_get_queue_item,
    ),
    MCPToolSpec(
        name="list_queue_items",
        description="List recent queue items owned by the current user (or all items for admins).",
        input_schema={
            "type": "object",
            "properties": {
                "queue_id": {"type": "string", "default": DEFAULT_QUEUE_ID},
                "status": {"type": "string", "enum": ["pending", "in_progress", "completed", "failed", "canceled"]},
                "limit": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100},
            },
        },
        handler=_tool_list_queue_items,
    ),
    MCPToolSpec(
        name="cancel_queue_item",
        description="Cancel a pending or in-progress queue item.",
        input_schema={
            "type": "object",
            "properties": {
                "item_id": {"type": "integer"},
            },
            "required": ["item_id"],
        },
        handler=_tool_cancel_queue_item,
    ),
)

TOOL_MAP: dict[str, MCPToolSpec] = {spec.name: spec for spec in TOOL_SPECS}


def list_tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "inputSchema": spec.input_schema,
        }
        for spec in TOOL_SPECS
    ]


async def call_tool(name: str, arguments: dict[str, Any], current_user: TokenData) -> dict[str, Any]:
    spec = TOOL_MAP.get(name)
    if spec is None:
        return {
            "content": [
                {"type": "text", "text": f"Unknown tool '{name}'. Call `tools/list` to inspect available tools."}
            ],
            "isError": True,
        }
    try:
        content = await spec.handler(arguments, current_user)
        return {"content": content, "isError": False}
    except MCPToolError as exc:
        return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, str) else json.dumps(exc.detail)
        return {"content": [{"type": "text", "text": f"Error ({exc.status_code}): {detail}"}], "isError": True}
    except (UnknownModelException, GraphBuildError) as exc:
        return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
    except Exception as exc:
        ApiDependencies.invoker.services.logger.exception(f"MCP tool '{name}' failed unexpectedly")
        return {"content": [{"type": "text", "text": f"Tool '{name}' failed: {exc}"}], "isError": True}
