"""Tests for the built-in Streamable HTTP MCP server (`/mcp`) and graph builders."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers import app_info
from invokeai.app.api.routers import mcp as mcp_router_mod
from invokeai.app.api_app import app
from invokeai.app.services.auth.token_service import TokenData, create_access_token, set_jwt_secret
from invokeai.app.services.config.config_default import InvokeAIAppConfig, load_and_migrate_config
from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.mcp import tools as mcp_tools
from invokeai.app.services.mcp.graph_builders import (
    GraphBuildError,
    build_image_generation_graph,
    build_upscale_image_graph,
    build_upscale_video_graph,
    build_video_generation_graph,
)
from invokeai.app.services.mcp.protocol import MAX_JSONRPC_BATCH_SIZE
from invokeai.app.services.names.names_default import SimpleNameService
from invokeai.app.services.urls.urls_default import LocalUrlService
from invokeai.app.services.users.users_common import UserCreateRequest
from invokeai.app.services.workflow_records.workflow_records_common import WorkflowCategory
from invokeai.backend.model_manager.taxonomy import BaseModelType, ClipVariantType, ModelFormat, ModelType


class _MockApiDependencies(ApiDependencies):
    invoker: Invoker

    def __init__(self, invoker: Invoker) -> None:
        self.invoker = invoker


def _make_png_bytes(width: int = 16, height: int = 16, color: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _fake_model_config(
    key: str,
    name: str,
    base: BaseModelType,
    model_type: ModelType = ModelType.Main,
    model_format: ModelFormat = ModelFormat.Checkpoint,
    variant: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        key=key,
        hash=f"hash-{key}",
        name=name,
        base=base,
        type=model_type,
        format=model_format,
        variant=variant,
        description=f"Test model {name}",
        submodels={},
    )


class _FakeModelStore:
    def __init__(self, models: list[Any]) -> None:
        self._by_key = {m.key: m for m in models}

    def get_model(self, key: str) -> Any:
        from invokeai.app.services.model_records.model_records_base import UnknownModelException

        if key not in self._by_key:
            raise UnknownModelException(f"Unknown model {key}")
        return self._by_key[key]

    def search_by_attr(
        self,
        model_name: str | None = None,
        base_model: BaseModelType | None = None,
        model_type: ModelType | None = None,
        model_format: ModelFormat | None = None,
    ) -> list[Any]:
        out = []
        for m in self._by_key.values():
            if model_name is not None and m.name != model_name:
                continue
            if base_model is not None and m.base != base_model:
                continue
            if model_type is not None and m.type != model_type:
                continue
            if model_format is not None and m.format != model_format:
                continue
            out.append(m)
        return out


@pytest.fixture
def mcp_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker):
    """Configure an isolated config, storage, JWT secret, patched ApiDependencies, and TestClient."""
    set_jwt_secret("mcp-test-secret-key-not-for-production")
    config_path = tmp_path / "invokeai.yaml"
    config_path.write_text("schema_version: 4.0.2\nmultiuser: false\nmcp_enabled: false\n")
    config = load_and_migrate_config(config_path)
    # Point config root and config file to tmp_path so runtime_config writes never touch host files.
    config._root = tmp_path
    config._config_file = config_path

    # Wire real lightweight image file/name/url services so upload_image / get_image work end-to-end.
    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    mock_invoker.services.configuration = config
    mock_invoker.services.names = SimpleNameService()
    mock_invoker.services.urls = LocalUrlService()
    mock_invoker.services.image_files = DiskImageFileStorage(images_dir)
    mock_invoker.services.images.start(mock_invoker)

    mock_deps = _MockApiDependencies(mock_invoker)

    for module_path in (
        "invokeai.app.api.auth_dependencies",
        "invokeai.app.api.routers._access",
        "invokeai.app.api.routers.app_info",
        "invokeai.app.api.routers.image_move_maintenance",
        "invokeai.app.api.routers.session_queue",
        "invokeai.app.services.mcp.tools",
    ):
        monkeypatch.setattr(f"{module_path}.ApiDependencies", mock_deps)

    monkeypatch.setattr(app_info, "get_config", lambda: config)
    monkeypatch.setattr(mcp_router_mod, "get_config", lambda: config)
    monkeypatch.setattr(mcp_tools, "get_config", lambda: config)
    monkeypatch.setattr(mcp_tools, "QUEUE_POLL_INTERVAL_SECONDS", 0.01)

    return SimpleNamespace(
        client=TestClient(app),
        config=config,
        config_path=config_path,
        invoker=mock_invoker,
    )


def _rpc(method: str, params: dict[str, Any] | None = None, msg_id: Any = 1) -> dict[str, Any]:
    body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        body["params"] = params
    if msg_id is not None:
        body["id"] = msg_id
    return body


def _make_user_headers(
    invoker: Invoker, email: str, display_name: str, *, is_admin: bool = False
) -> tuple[str, dict[str, str]]:
    user = invoker.services.users.create(
        UserCreateRequest(email=email, display_name=display_name, password="Password123", is_admin=is_admin)
    )
    token = create_access_token(
        TokenData(user_id=user.user_id, email=user.email, is_admin=is_admin, token_epoch=user.token_epoch)
    )
    return user.user_id, {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# Config & live toggle
# ---------------------------------------------------------------------------


def test_mcp_enabled_default_is_false() -> None:
    assert InvokeAIAppConfig().mcp_enabled is False


def test_mcp_disabled_returns_404_and_live_toggle_enables_immediately(mcp_env: Any) -> None:
    client: TestClient = mcp_env.client

    # Disabled by default across all HTTP methods.
    assert client.post("/mcp", json=_rpc("ping")).status_code == 404
    assert client.get("/mcp").status_code == 404
    assert client.delete("/mcp").status_code == 404

    # Explicit null must be rejected with 422.
    res_null = client.patch("/api/v1/app/runtime_config", json={"mcp_enabled": None})
    assert res_null.status_code == 422

    # Enable live via PATCH /api/v1/app/runtime_config.
    res_enable = client.patch("/api/v1/app/runtime_config", json={"mcp_enabled": True})
    assert res_enable.status_code == 200
    assert res_enable.json()["config"]["mcp_enabled"] is True

    persisted = yaml.safe_load(mcp_env.config_path.read_text())
    assert persisted["mcp_enabled"] is True

    # Immediately active without restart.
    ping_res = client.post("/mcp", json=_rpc("ping"))
    assert ping_res.status_code == 200
    assert ping_res.json() == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert client.get("/mcp").status_code == 405
    assert client.delete("/mcp").status_code == 204

    # Disable live again.
    res_disable = client.patch("/api/v1/app/runtime_config", json={"mcp_enabled": False})
    assert res_disable.status_code == 200
    assert res_disable.json()["config"]["mcp_enabled"] is False
    assert client.post("/mcp", json=_rpc("ping")).status_code == 404


# ---------------------------------------------------------------------------
# Multiuser authentication, CSRF & cross-user isolation
# ---------------------------------------------------------------------------


def test_mcp_enforces_jwt_auth_and_admin_toggle_in_multiuser_mode(mcp_env: Any) -> None:
    mcp_env.config.mcp_enabled = True
    mcp_env.config.multiuser = True
    client: TestClient = mcp_env.client

    # No credentials -> 401
    assert client.post("/mcp", json=_rpc("ping")).status_code == 401
    assert client.get("/mcp").status_code == 401
    assert client.delete("/mcp").status_code == 401

    _, user_headers = _make_user_headers(mcp_env.invoker, "alice@example.com", "Alice", is_admin=False)

    # Non-admin cannot toggle mcp_enabled via runtime_config.
    toggle_res = client.patch("/api/v1/app/runtime_config", json={"mcp_enabled": False}, headers=user_headers)
    assert toggle_res.status_code == 403

    res = client.post("/mcp", json=_rpc("ping"), headers=user_headers)
    assert res.status_code == 200
    assert res.json()["result"] == {}


def test_mcp_admin_only_guards_block_non_admin_users(mcp_env: Any, tmp_path: Path) -> None:
    mcp_env.config.mcp_enabled = True
    mcp_env.config.multiuser = True
    client: TestClient = mcp_env.client

    _, headers = _make_user_headers(mcp_env.invoker, "bob@example.com", "Bob", is_admin=False)

    # install_model must be denied to non-admins.
    res_install = client.post(
        "/mcp",
        json=_rpc("tools/call", {"name": "install_model", "arguments": {"source": "org/repo"}}),
        headers=headers,
    )
    assert res_install.status_code == 200
    assert res_install.json()["result"]["isError"] is True
    assert "Administrator" in res_install.json()["result"]["content"][0]["text"]

    # local_path image/video upload must be denied to non-admins.
    secret_file = tmp_path / "secret.png"
    secret_file.write_bytes(_make_png_bytes())

    for tool_name in ("upload_image", "upload_video"):
        res = client.post(
            "/mcp",
            json=_rpc("tools/call", {"name": tool_name, "arguments": {"local_path": str(secret_file)}}),
            headers=headers,
        )
        assert res.status_code == 200
        assert res.json()["result"]["isError"] is True
        assert "Administrator" in res.json()["result"]["content"][0]["text"]


def test_mcp_cross_user_isolation(mcp_env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    mcp_env.config.mcp_enabled = True
    mcp_env.config.multiuser = True
    client: TestClient = mcp_env.client

    user_a_id, headers_a = _make_user_headers(mcp_env.invoker, "usera@example.com", "User A", is_admin=False)
    _, headers_b = _make_user_headers(mcp_env.invoker, "userb@example.com", "User B", is_admin=False)

    # User A creates a private board and uploads an image.
    board_res = client.post(
        "/mcp",
        json=_rpc("tools/call", {"name": "create_board", "arguments": {"board_name": "A Private"}}),
        headers=headers_a,
    )
    assert board_res.json()["result"]["isError"] is False
    board_id = json.loads(board_res.json()["result"]["content"][0]["text"])["board_id"]

    png_b64 = base64.b64encode(_make_png_bytes()).decode("ascii")
    img_res = client.post(
        "/mcp",
        json=_rpc("tools/call", {"name": "upload_image", "arguments": {"base64_data": png_b64, "board_id": board_id}}),
        headers=headers_a,
    )
    assert img_res.json()["result"]["isError"] is False
    image_name = json.loads(img_res.json()["result"]["content"][0]["text"])["image_name"]

    # User B cannot read User A's image or private board.
    b_img = client.post(
        "/mcp",
        json=_rpc("tools/call", {"name": "get_image", "arguments": {"image_name": image_name}}),
        headers=headers_b,
    )
    assert b_img.json()["result"]["isError"] is True

    b_board = client.post(
        "/mcp",
        json=_rpc("tools/call", {"name": "list_images", "arguments": {"board_id": board_id}}),
        headers=headers_b,
    )
    assert b_board.json()["result"]["isError"] is True

    # User B cannot read or cancel User A's queue item, and list_queue_items excludes it.
    fake_item_a = MagicMock(
        item_id=77,
        batch_id="b-77",
        session_id="s-77",
        queue_id="default",
        user_id=user_a_id,
        status="pending",
        error_type=None,
        error_message=None,
        created_at="2026-01-01T00:00:00Z",
        started_at=None,
        completed_at=None,
        session=SimpleNamespace(results={}),
    )
    fake_queue = SimpleNamespace(
        get_queue_item=MagicMock(return_value=fake_item_a),
        list_queue_items=MagicMock(return_value=SimpleNamespace(items=[fake_item_a])),
        cancel_queue_item=MagicMock(return_value=fake_item_a),
    )
    monkeypatch.setattr(mcp_env.invoker.services, "session_queue", fake_queue)

    b_get_q = client.post(
        "/mcp", json=_rpc("tools/call", {"name": "get_queue_item", "arguments": {"item_id": 77}}), headers=headers_b
    )
    assert b_get_q.json()["result"]["isError"] is True

    b_cancel_q = client.post(
        "/mcp", json=_rpc("tools/call", {"name": "cancel_queue_item", "arguments": {"item_id": 77}}), headers=headers_b
    )
    assert b_cancel_q.json()["result"]["isError"] is True

    b_list_q = client.post(
        "/mcp", json=_rpc("tools/call", {"name": "list_queue_items", "arguments": {}}), headers=headers_b
    )
    assert json.loads(b_list_q.json()["result"]["content"][0]["text"])["count"] == 0

    # User B cannot read User A's private workflow.
    private_wf = SimpleNamespace(
        workflow_id="wf-private",
        user_id=user_a_id,
        is_public=False,
        workflow=SimpleNamespace(meta=SimpleNamespace(category=WorkflowCategory.User)),
        model_dump=lambda mode="json": {"workflow_id": "wf-private"},
    )
    monkeypatch.setattr(
        mcp_env.invoker.services, "workflow_records", SimpleNamespace(get=MagicMock(return_value=private_wf))
    )
    b_wf = client.post(
        "/mcp",
        json=_rpc("tools/call", {"name": "get_workflow", "arguments": {"workflow_id": "wf-private"}}),
        headers=headers_b,
    )
    assert b_wf.json()["result"]["isError"] is True


def test_mcp_csrf_content_type_origin_and_batch_limits(mcp_env: Any) -> None:
    mcp_env.config.mcp_enabled = True
    client: TestClient = mcp_env.client

    # Non-JSON Content-Type -> 415 Unsupported Media Type.
    res_ct = client.post(
        "/mcp", content=b'{"jsonrpc":"2.0","id":1,"method":"ping"}', headers={"Content-Type": "text/plain"}
    )
    assert res_ct.status_code == 415

    # Disallowed cross-site Origin -> 403 Forbidden.
    res_bad_origin = client.post("/mcp", json=_rpc("ping"), headers={"Origin": "https://evil.example"})
    assert res_bad_origin.status_code == 403

    # Localhost Origin is permitted.
    res_local_origin = client.post("/mcp", json=_rpc("ping"), headers={"Origin": "http://localhost:9090"})
    assert res_local_origin.status_code == 200

    # Oversized JSON-RPC batch -> -32600 Invalid Request.
    oversized_batch = [_rpc("ping", msg_id=i) for i in range(MAX_JSONRPC_BATCH_SIZE + 1)]
    res_batch = client.post("/mcp", json=oversized_batch)
    assert res_batch.status_code == 200
    assert res_batch.json()["error"]["code"] == -32600


def test_mcp_url_upload_rejects_non_http_and_loopback_urls(mcp_env: Any) -> None:
    mcp_env.config.mcp_enabled = True
    mcp_env.config.allow_private_download_urls = False
    client: TestClient = mcp_env.client

    for bad_url in ("file:///etc/passwd", "ftp://example.com/a.png", "http://127.0.0.1:9090/a.png"):
        res = client.post(
            "/mcp",
            json=_rpc("tools/call", {"name": "upload_image", "arguments": {"url": bad_url}}),
        )
        assert res.status_code == 200
        result = res.json()["result"]
        assert result["isError"] is True


# ---------------------------------------------------------------------------
# Protocol: initialize, notifications, tools/list, resources, errors
# ---------------------------------------------------------------------------


def test_mcp_protocol_lifecycle_resources_and_tool_discovery(mcp_env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    mcp_env.config.mcp_enabled = True
    client: TestClient = mcp_env.client

    # Protocol version negotiation: 2024-11-05 and 2025-03-26.
    for ver in ("2024-11-05", "2025-03-26"):
        init = client.post(
            "/mcp",
            json=_rpc("initialize", {"protocolVersion": ver, "capabilities": {}, "clientInfo": {"name": "test"}}),
        )
        assert init.status_code == 200
        assert init.headers["MCP-Protocol-Version"] == ver
        payload = init.json()["result"]
        assert payload["protocolVersion"] == ver
        assert payload["serverInfo"]["name"] == "invokeai"

    # Notification returns 202 Accepted with empty body.
    notif = client.post("/mcp", json=_rpc("notifications/initialized", msg_id=None))
    assert notif.status_code == 202
    assert notif.content == b""

    # Invalid JSON -> 400 with -32700 parse error.
    bad_json = client.post("/mcp", content=b"{not-json", headers={"Content-Type": "application/json"})
    assert bad_json.status_code == 400
    assert bad_json.json()["error"]["code"] == -32700

    # Unknown method -> -32601.
    unknown = client.post("/mcp", json=_rpc("no/such/method"))
    assert unknown.status_code == 200
    assert unknown.json()["error"]["code"] == -32601

    # tools/list exposes all core tools.
    tools_res = client.post("/mcp", json=_rpc("tools/list"))
    assert tools_res.status_code == 200
    tool_names = {t["name"] for t in tools_res.json()["result"]["tools"]}
    expected = {
        "get_server_status",
        "list_models",
        "list_starter_models",
        "install_model",
        "upload_image",
        "upload_video",
        "list_images",
        "get_image",
        "list_videos",
        "get_video",
        "list_boards",
        "create_board",
        "generate_image",
        "upscale_image",
        "generate_video",
        "upscale_video",
        "list_workflows",
        "get_workflow",
        "list_invocation_types",
        "get_invocation_schema",
        "enqueue_graph",
        "get_queue_item",
        "list_queue_items",
        "cancel_queue_item",
    }
    assert expected.issubset(tool_names)

    # resources/list & resources/read (invokeai://status).
    res_list = client.post("/mcp", json=_rpc("resources/list"))
    assert res_list.status_code == 200
    uris = {r["uri"] for r in res_list.json()["result"]["resources"]}
    assert {"invokeai://status", "invokeai://models", "invokeai://boards", "invokeai://workflows"} <= uris

    monkeypatch.setattr(
        mcp_env.invoker.services,
        "session_queue",
        SimpleNamespace(
            get_queue_status=MagicMock(return_value=SimpleNamespace(model_dump=lambda mode="json": {"total": 0}))
        ),
    )
    monkeypatch.setattr(
        mcp_env.invoker.services,
        "session_processor",
        SimpleNamespace(
            get_status=MagicMock(return_value=SimpleNamespace(model_dump=lambda mode="json": {"is_started": True}))
        ),
    )
    read_res = client.post("/mcp", json=_rpc("resources/read", {"uri": "invokeai://status"}))
    assert read_res.status_code == 200
    contents = read_res.json()["result"]["contents"]
    assert len(contents) == 1
    assert contents[0]["uri"] == "invokeai://status"
    status_data = json.loads(contents[0]["text"])
    assert status_data["mcp_enabled"] is True
    assert status_data["queue"] == {"total": 0}


# ---------------------------------------------------------------------------
# Media upload & retrieval
# ---------------------------------------------------------------------------


def test_mcp_upload_and_get_image_roundtrip(mcp_env: Any) -> None:
    mcp_env.config.mcp_enabled = True
    client: TestClient = mcp_env.client

    png_b64 = base64.b64encode(_make_png_bytes(32, 24)).decode("ascii")
    upload_res = client.post(
        "/mcp",
        json=_rpc(
            "tools/call",
            {
                "name": "upload_image",
                "arguments": {"base64_data": f"data:image/png;base64,{png_b64}", "image_category": "user"},
            },
        ),
    )
    assert upload_res.status_code == 200
    result = upload_res.json()["result"]
    assert result["isError"] is False
    uploaded = json.loads(result["content"][0]["text"])
    assert uploaded["width"] == 32
    assert uploaded["height"] == 24
    image_name = uploaded["image_name"]

    get_res = client.post(
        "/mcp",
        json=_rpc(
            "tools/call",
            {"name": "get_image", "arguments": {"image_name": image_name, "include_image_data": True}},
        ),
    )
    assert get_res.status_code == 200
    get_result = get_res.json()["result"]
    assert get_result["isError"] is False
    assert len(get_result["content"]) == 2
    assert get_result["content"][1]["type"] == "image"
    assert get_result["content"][1]["mimeType"] in ("image/png", "image/webp")


# ---------------------------------------------------------------------------
# Invocation discovery & enqueue_graph
# ---------------------------------------------------------------------------


def test_mcp_invocation_discovery_and_enqueue_graph(mcp_env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    mcp_env.config.mcp_enabled = True
    client: TestClient = mcp_env.client

    list_res = client.post(
        "/mcp",
        json=_rpc("tools/call", {"name": "list_invocation_types", "arguments": {"search": "spandrel_video_upscale"}}),
    )
    assert list_res.status_code == 200
    listed = json.loads(list_res.json()["result"]["content"][0]["text"])
    assert any(inv["type"] == "spandrel_video_upscale" for inv in listed["invocations"])

    schema_res = client.post(
        "/mcp",
        json=_rpc("tools/call", {"name": "get_invocation_schema", "arguments": {"invocation_type": "string"}}),
    )
    assert schema_res.status_code == 200
    schema_payload = json.loads(schema_res.json()["result"]["content"][0]["text"])
    assert schema_payload["invocation_type"] == "string"
    assert "properties" in schema_payload["schema"]

    fake_batch_result = SimpleNamespace(
        queue_id="default",
        batch=SimpleNamespace(batch_id="batch-1"),
        item_ids=[42],
        enqueued=1,
    )
    fake_queue_item = MagicMock(
        item_id=42,
        batch_id="batch-1",
        session_id="sess-1",
        queue_id="default",
        user_id="system",
        status="completed",
        error_type=None,
        error_message=None,
        created_at="2026-01-01T00:00:00Z",
        started_at="2026-01-01T00:00:01Z",
        completed_at="2026-01-01T00:00:02Z",
        session=SimpleNamespace(results={"s1": {"type": "string_output", "value": "hello"}}),
    )
    monkeypatch.setattr(
        mcp_env.invoker.services,
        "session_queue",
        SimpleNamespace(
            enqueue_batch=AsyncMock(return_value=fake_batch_result),
            get_queue_item=MagicMock(return_value=fake_queue_item),
        ),
    )

    enq_res = client.post(
        "/mcp",
        json=_rpc(
            "tools/call",
            {
                "name": "enqueue_graph",
                "arguments": {
                    "graph": {"nodes": {"s1": {"id": "s1", "type": "string", "value": "hello"}}, "edges": []},
                    "wait": True,
                },
            },
        ),
    )
    assert enq_res.status_code == 200
    enq_result = enq_res.json()["result"]
    assert enq_result["isError"] is False
    data = json.loads(enq_result["content"][0]["text"])
    assert data["item_id"] == 42
    assert data["status"] == "completed"
    assert data["timed_out"] is False


# ---------------------------------------------------------------------------
# Graph builders: image, adetailer, upscale, video
# ---------------------------------------------------------------------------


def test_build_image_generation_graph_sd1_sdxl_adetailer_and_flux() -> None:
    store = _FakeModelStore(
        [
            _fake_model_config("sd1-key", "SD 1.5", BaseModelType.StableDiffusion1),
            _fake_model_config("sd1-lora", "Detail LoRA", BaseModelType.StableDiffusion1, ModelType.LoRA),
            _fake_model_config("sdxl-key", "SDXL Base", BaseModelType.StableDiffusionXL),
            _fake_model_config("flux-key", "FLUX.1 Dev", BaseModelType.Flux),
            _fake_model_config("t5-key", "T5 XXL", BaseModelType.Any, ModelType.T5Encoder),
            _fake_model_config("clip-key", "CLIP L", BaseModelType.Any, ModelType.CLIPEmbed, variant=ClipVariantType.L),
            _fake_model_config("flux-vae", "FLUX VAE", BaseModelType.Flux, ModelType.VAE),
        ]
    )

    # SD 1.5 with LoRA
    sd1_graph, sd1_meta = build_image_generation_graph(
        store,
        prompt="a cat",
        model_key="sd1-key",
        loras=[{"model_key": "sd1-lora", "weight": 0.8}],
        seed=123,
    )
    assert sd1_meta["base_model"] == "sd-1"
    assert sd1_graph.nodes["model_loader"].get_type() == "main_model_loader"
    assert sd1_graph.nodes["lora_0"].get_type() == "lora_loader"

    # SDXL img2img + ADetailer face pass
    sdxl_graph, sdxl_meta = build_image_generation_graph(
        store,
        prompt="portrait",
        model_name="SDXL Base",
        init_image_name="ref.png",
        denoising_strength=0.6,
        adetailer=[{"detector": "face", "resolution": 768, "strength": 0.4}],
        board_id="board-1",
    )
    assert sdxl_meta["output_node_id"] == "save_image"
    assert sdxl_graph.nodes["i2l"].get_type() == "i2l"
    assert sdxl_graph.nodes["detailer_0_detect"].get_type() == "yolo_detect"
    assert sdxl_graph.nodes["detailer_0_loop"].get_type() == "for"
    assert sdxl_graph.nodes["detailer_0_crop"].get_type() == "detailer_prepare_crop"
    assert sdxl_graph.nodes["detailer_0_blend"].get_type() == "detailer_composite"
    assert sdxl_graph.nodes["detailer_0_return"].get_type() == "for_return"
    assert any(e.type == "loop_linkage" for e in sdxl_graph.edges)

    # FLUX auto-resolves T5, CLIP-L, and VAE
    flux_graph, flux_meta = build_image_generation_graph(store, prompt="cyberpunk city", model_key="flux-key")
    assert flux_meta["base_model"] == "flux"
    assert flux_graph.nodes["model_loader"].get_type() == "flux_model_loader"
    assert flux_graph.nodes["flux_denoise"].get_type() == "flux_denoise"

    # FLUX missing companions produces an actionable error.
    incomplete_store = _FakeModelStore([_fake_model_config("flux-key", "FLUX.1 Dev", BaseModelType.Flux)])
    with pytest.raises(GraphBuildError, match="companion models"):
        build_image_generation_graph(incomplete_store, prompt="hello", model_key="flux-key")


def test_build_upscale_and_video_generation_graphs() -> None:
    store = _FakeModelStore(
        [
            _fake_model_config("up-key", "RealESRGAN 2x", BaseModelType.Any, ModelType.SpandrelImageToImage),
            _fake_model_config("wan-key", "Wan 2.2", BaseModelType.Wan, model_format=ModelFormat.Diffusers),
            _fake_model_config("h3-key", "MiniMax H3", BaseModelType.MiniMaxH3, model_format=ModelFormat.Diffusers),
            _fake_model_config("ltx-key", "LTX-2.5", BaseModelType.LTX2, model_format=ModelFormat.Diffusers),
            _fake_model_config("gemma-key", "Gemma 4", BaseModelType.LTX2, ModelType.Gemma4Encoder),
        ]
    )

    up_img_graph, _ = build_upscale_image_graph(store, image_name="a.png", scale=2.0)
    assert up_img_graph.nodes["upscale_output"].get_type() == "spandrel_image_to_image_autoscale"

    up_vid_graph, _ = build_upscale_video_graph(store, video_name="v.mp4", scale=2.0)
    assert up_vid_graph.nodes["video_output"].get_type() == "spandrel_video_upscale"
    with pytest.raises(GraphBuildError, match="between 1.5 and 4.0"):
        build_upscale_video_graph(store, video_name="v.mp4", scale=1.0)

    # Wan I2V + post-upscale
    wan_graph, wan_meta = build_video_generation_graph(
        store,
        prompt="waves crashing",
        model_key="wan-key",
        first_frame_image_name="first.png",
        post_upscale_model_key="up-key",
        post_upscale_scale=2.0,
    )
    assert wan_meta["output_node_id"] == "post_video_upscale"
    assert wan_graph.nodes["ref_image_encoder"].get_type() == "wan_ref_image_encoder"
    assert wan_graph.nodes["post_video_upscale"].get_type() == "spandrel_video_upscale"

    # MiniMax H3 defaults (width=1344, num_frames=141) & validation
    h3_graph, h3_meta = build_video_generation_graph(store, prompt="forest rain", model_key="h3-key")
    assert h3_meta["width"] == 1344
    assert h3_meta["num_frames"] == 141
    assert h3_graph.nodes["denoise_latents"].get_type() == "minimax_h3_denoise"
    assert h3_graph.nodes["video_output"].get_type() == "minimax_h3_latents_to_video"

    with pytest.raises(GraphBuildError, match="multiples of 32"):
        build_video_generation_graph(store, prompt="forest rain", model_key="h3-key", width=1366)
    with pytest.raises(GraphBuildError, match="num_frames"):
        build_video_generation_graph(store, prompt="forest rain", model_key="h3-key", num_frames=145)

    # LTX-2 with cfg_scale=1.0 sets audio_cfg_scale=1.0 so negative_conditioning is not required
    ltx_graph, _ = build_video_generation_graph(store, prompt="sunrise", model_key="ltx-key", cfg_scale=1.0)
    assert ltx_graph.nodes["denoise_latents"].get_type() == "ltx2_denoise"
    assert ltx_graph.nodes["denoise_latents"].audio_cfg_scale == 1.0
    assert ltx_graph.nodes["video_output"].get_type() == "ltx2_latents_to_video"

    # LTX-2 missing Gemma-4 produces clear actionable error.
    no_gemma_store = _FakeModelStore(
        [_fake_model_config("ltx-key", "LTX-2.5", BaseModelType.LTX2, model_format=ModelFormat.Diffusers)]
    )
    with pytest.raises(GraphBuildError, match="Gemma-4"):
        build_video_generation_graph(no_gemma_store, prompt="sunrise", model_key="ltx-key")
