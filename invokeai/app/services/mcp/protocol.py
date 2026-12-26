"""MCP Streamable HTTP (JSON-RPC 2.0) protocol dispatcher for InvokeAI."""

from __future__ import annotations

import json
from typing import Any

from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.mcp.tools import call_tool, list_tool_definitions
from invokeai.version import __version__

SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]
MAX_JSONRPC_BATCH_SIZE = 20

# Standard JSON-RPC 2.0 error codes
JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

MCP_SERVER_INSTRUCTIONS = (
    "InvokeAI MCP server. Use `list_models` to inspect installed image/video models, "
    "`upload_image` / `upload_video` to upload reference media, `generate_image` / `upscale_image` "
    "for image generation (SD 1.5, SDXL, FLUX, LoRAs, ADetailer, Spandrel upscaling), "
    "`generate_video` / `upscale_video` for video generation (Wan 2.2, MiniMax H3, LTX-2), "
    "and `list_invocation_types` + `get_invocation_schema` + `enqueue_graph` to run any InvokeAI node graph."
)

RESOURCES: tuple[dict[str, str], ...] = (
    {
        "uri": "invokeai://status",
        "name": "Server Status",
        "description": "InvokeAI version, queue status, and processor status.",
        "mimeType": "application/json",
    },
    {
        "uri": "invokeai://models",
        "name": "Installed Models",
        "description": "All models currently installed in InvokeAI.",
        "mimeType": "application/json",
    },
    {
        "uri": "invokeai://boards",
        "name": "Gallery Boards",
        "description": "Gallery boards visible to the current user.",
        "mimeType": "application/json",
    },
    {
        "uri": "invokeai://workflows",
        "name": "Workflows",
        "description": "Saved and bundled InvokeAI workflows visible to the current user.",
        "mimeType": "application/json",
    },
)

_RESOURCE_TOOL_MAP: dict[str, str] = {
    "invokeai://status": "get_server_status",
    "invokeai://models": "list_models",
    "invokeai://boards": "list_boards",
    "invokeai://workflows": "list_workflows",
}


def jsonrpc_result(msg_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def jsonrpc_error(msg_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": err}


def negotiate_protocol_version(requested: str | None) -> str:
    if requested and requested in SUPPORTED_PROTOCOL_VERSIONS:
        return requested
    return DEFAULT_PROTOCOL_VERSION


async def handle_jsonrpc_message(
    message: Any,
    current_user: TokenData,
) -> tuple[dict[str, Any] | None, str]:
    """Handle a single JSON-RPC 2.0 request/notification.

    Returns ``(response_or_none, protocol_version)``. A ``None`` response indicates a notification
    that requires HTTP 202 Accepted with no JSON-RPC response body.
    """
    if not isinstance(message, dict):
        return jsonrpc_error(
            None, JSONRPC_INVALID_REQUEST, "Invalid Request: expected JSON object"
        ), DEFAULT_PROTOCOL_VERSION

    if message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
        return (
            jsonrpc_error(
                message.get("id"), JSONRPC_INVALID_REQUEST, "Invalid Request: missing jsonrpc '2.0' or method"
            ),
            DEFAULT_PROTOCOL_VERSION,
        )

    method: str = message["method"]
    params = message.get("params")
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        if "id" not in message:
            return None, DEFAULT_PROTOCOL_VERSION
        return (
            jsonrpc_error(message.get("id"), JSONRPC_INVALID_PARAMS, "Invalid params: expected JSON object"),
            DEFAULT_PROTOCOL_VERSION,
        )

    is_notification = "id" not in message
    msg_id = message.get("id")

    if method == "notifications/initialized" or (is_notification and method.startswith("notifications/")):
        return None, DEFAULT_PROTOCOL_VERSION

    if method == "initialize":
        requested_version = params.get("protocolVersion") if isinstance(params.get("protocolVersion"), str) else None
        version = negotiate_protocol_version(requested_version)
        if is_notification:
            return None, version
        return (
            jsonrpc_result(
                msg_id,
                {
                    "protocolVersion": version,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": "invokeai",
                        "version": __version__,
                    },
                    "instructions": MCP_SERVER_INSTRUCTIONS,
                },
            ),
            version,
        )

    if method == "ping":
        if is_notification:
            return None, DEFAULT_PROTOCOL_VERSION
        return jsonrpc_result(msg_id, {}), DEFAULT_PROTOCOL_VERSION

    if method == "tools/list":
        if is_notification:
            return None, DEFAULT_PROTOCOL_VERSION
        return jsonrpc_result(msg_id, {"tools": list_tool_definitions()}), DEFAULT_PROTOCOL_VERSION

    if method == "tools/call":
        tool_name = params.get("name")
        tool_args = params.get("arguments")
        if not isinstance(tool_name, str) or not tool_name:
            if is_notification:
                return None, DEFAULT_PROTOCOL_VERSION
            return (
                jsonrpc_error(msg_id, JSONRPC_INVALID_PARAMS, "Missing or invalid tool `name`."),
                DEFAULT_PROTOCOL_VERSION,
            )
        if tool_args is None:
            tool_args = {}
        elif not isinstance(tool_args, dict):
            if is_notification:
                return None, DEFAULT_PROTOCOL_VERSION
            return (
                jsonrpc_error(msg_id, JSONRPC_INVALID_PARAMS, "Tool `arguments` must be a JSON object."),
                DEFAULT_PROTOCOL_VERSION,
            )
        result = await call_tool(tool_name, tool_args, current_user)
        if is_notification:
            return None, DEFAULT_PROTOCOL_VERSION
        return jsonrpc_result(msg_id, result), DEFAULT_PROTOCOL_VERSION

    if method == "resources/list":
        if is_notification:
            return None, DEFAULT_PROTOCOL_VERSION
        return jsonrpc_result(msg_id, {"resources": list(RESOURCES)}), DEFAULT_PROTOCOL_VERSION

    if method == "resources/read":
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            if is_notification:
                return None, DEFAULT_PROTOCOL_VERSION
            return (
                jsonrpc_error(msg_id, JSONRPC_INVALID_PARAMS, "Missing or invalid resource `uri`."),
                DEFAULT_PROTOCOL_VERSION,
            )
        tool_name = _RESOURCE_TOOL_MAP.get(uri)
        if tool_name is None:
            if is_notification:
                return None, DEFAULT_PROTOCOL_VERSION
            return (
                jsonrpc_error(msg_id, JSONRPC_INVALID_PARAMS, f"Unknown resource URI '{uri}'."),
                DEFAULT_PROTOCOL_VERSION,
            )
        tool_res = await call_tool(tool_name, {}, current_user)
        text = tool_res["content"][0]["text"] if tool_res.get("content") else json.dumps({})
        if tool_res.get("isError"):
            if is_notification:
                return None, DEFAULT_PROTOCOL_VERSION
            return jsonrpc_error(msg_id, JSONRPC_INTERNAL_ERROR, text), DEFAULT_PROTOCOL_VERSION
        if is_notification:
            return None, DEFAULT_PROTOCOL_VERSION
        return (
            jsonrpc_result(
                msg_id,
                {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": text,
                        }
                    ]
                },
            ),
            DEFAULT_PROTOCOL_VERSION,
        )

    if is_notification:
        return None, DEFAULT_PROTOCOL_VERSION
    return jsonrpc_error(msg_id, JSONRPC_METHOD_NOT_FOUND, f"Method not found: '{method}'"), DEFAULT_PROTOCOL_VERSION


async def handle_mcp_payload(
    payload: Any,
    current_user: TokenData,
) -> tuple[dict[str, Any] | list[dict[str, Any]] | None, str]:
    """Handle a parsed JSON-RPC 2.0 payload (single object or batch list)."""
    if isinstance(payload, list):
        if len(payload) == 0:
            return (
                jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "Invalid Request: empty batch"),
                DEFAULT_PROTOCOL_VERSION,
            )
        if len(payload) > MAX_JSONRPC_BATCH_SIZE:
            return (
                jsonrpc_error(
                    None,
                    JSONRPC_INVALID_REQUEST,
                    f"Invalid Request: batch size {len(payload)} exceeds maximum ({MAX_JSONRPC_BATCH_SIZE})",
                ),
                DEFAULT_PROTOCOL_VERSION,
            )
        responses: list[dict[str, Any]] = []
        negotiated = DEFAULT_PROTOCOL_VERSION
        for item in payload:
            resp, version = await handle_jsonrpc_message(item, current_user)
            if version != DEFAULT_PROTOCOL_VERSION:
                negotiated = version
            if resp is not None:
                responses.append(resp)
        if not responses:
            return None, negotiated
        return responses, negotiated

    return await handle_jsonrpc_message(payload, current_user)
