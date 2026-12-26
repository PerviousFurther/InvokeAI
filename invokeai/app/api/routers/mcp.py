"""Streamable HTTP MCP server endpoint (`/mcp`) for InvokeAI."""

from __future__ import annotations

import asyncio
import json
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from invokeai.app.api.auth_dependencies import CurrentUserOrDefault
from invokeai.app.services.config.config_default import get_config
from invokeai.app.services.mcp.protocol import (
    JSONRPC_PARSE_ERROR,
    handle_mcp_payload,
    jsonrpc_error,
)

# Ingress caps enforced by RequestBodyLimitASGIMiddleware in api_app.py.
MAX_MCP_REQUEST_BODY_BYTES = 64 * 1024 * 1024  # 64 MiB
MAX_CONCURRENT_MCP_REQUESTS = 16
MAX_CONCURRENT_MCP_REQUESTS_PER_USER = 4
MCP_IDLE_TIMEOUT_SECONDS = 30.0
MCP_MAX_DURATION_SECONDS = 120.0

_JSON_THREAD_OFFLOAD_THRESHOLD_BYTES = 65536
_LOCALHOST_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

mcp_router = APIRouter(tags=["mcp"])


def _require_mcp_enabled() -> None:
    if not get_config().mcp_enabled:
        raise HTTPException(status_code=404, detail="MCP server is disabled")


def _validate_origin(request: Request) -> None:
    """Validate browser Origin headers to defend against cross-site request forgery / DNS rebinding.

    Non-browser MCP clients omit the Origin header and are allowed. When an Origin header is
    present, it must match the request Host, a localhost origin, or `config.allow_origins`.
    """
    origin = request.headers.get("origin")
    if not origin:
        return

    config = get_config()
    allow_origins = config.allow_origins or []
    if "*" in allow_origins or origin in allow_origins:
        return

    parsed = urlsplit(origin)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(status_code=403, detail="Disallowed Origin header")

    if parsed.hostname.lower() in _LOCALHOST_HOSTS:
        return

    host_header = request.headers.get("host", "").strip().lower()
    origin_netloc = parsed.netloc.lower()
    if host_header and origin_netloc == host_header:
        return

    raise HTTPException(status_code=403, detail="Disallowed Origin header")


MCPEnabledGuard = Annotated[None, Depends(_require_mcp_enabled)]
MCPOriginGuard = Annotated[None, Depends(_validate_origin)]


@mcp_router.post("/mcp", include_in_schema=False)
async def mcp_post(
    _: MCPEnabledGuard,
    __: MCPOriginGuard,
    current_user: CurrentUserOrDefault,
    request: Request,
) -> Response:
    """Handle Streamable HTTP MCP JSON-RPC 2.0 requests and notifications."""
    content_type = request.headers.get("content-type", "")
    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        return JSONResponse(
            status_code=415,
            content={"detail": "Content-Type must be application/json"},
        )

    raw_body = await request.body()
    try:
        if len(raw_body) > _JSON_THREAD_OFFLOAD_THRESHOLD_BYTES:
            payload = await asyncio.to_thread(json.loads, raw_body)
        else:
            payload = json.loads(raw_body)
    except Exception:
        return JSONResponse(
            status_code=400,
            content=jsonrpc_error(None, JSONRPC_PARSE_ERROR, "Parse error: invalid JSON"),
        )

    result, protocol_version = await handle_mcp_payload(payload, current_user)
    if result is None:
        return Response(status_code=202, headers={"MCP-Protocol-Version": protocol_version})

    return JSONResponse(
        status_code=200,
        content=result,
        headers={"MCP-Protocol-Version": protocol_version},
    )


@mcp_router.get("/mcp", include_in_schema=False)
async def mcp_get(
    _: MCPEnabledGuard,
    __: MCPOriginGuard,
    current_user: CurrentUserOrDefault,
) -> Response:
    """Stateless JSON response mode does not expose a standalone SSE stream."""
    return JSONResponse(
        status_code=405,
        content={"detail": "GET SSE stream is not supported; send JSON-RPC requests via POST /mcp"},
        headers={"Allow": "POST, DELETE"},
    )


@mcp_router.delete("/mcp", include_in_schema=False)
async def mcp_delete(
    _: MCPEnabledGuard,
    __: MCPOriginGuard,
    current_user: CurrentUserOrDefault,
) -> Response:
    """Acknowledge stateless session termination."""
    return Response(status_code=204)
