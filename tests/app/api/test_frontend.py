import sys
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Mount, Route
from starlette.testclient import TestClient

from invokeai.app.api.frontend import mount_frontend
from invokeai.frontend.cli.arg_parser import InvokeAIArgs


@pytest.fixture
def frontend_root(tmp_path: Path) -> Path:
    root = tmp_path / "webv2"
    bundle = root / "dist"
    (bundle / "assets").mkdir(parents=True)
    (bundle / "index.html").write_text("default frontend")
    (bundle / "assets" / "main.js").write_text("console.log('default frontend')")
    (root / "static" / "docs").mkdir(parents=True)
    (root / "static" / "docs" / "invoke-favicon-docs.svg").write_text("<svg>docs favicon</svg>")
    return root


@pytest.mark.parametrize("prefix", ["", "/invoke"])
@pytest.mark.parametrize("flags", [[], ["--webv2"]])
def test_launch_serves_bundle_and_preserves_api_and_docs(
    frontend_root: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str], prefix: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["invokeai-web", *flags])
    monkeypatch.setattr(InvokeAIArgs, "args", None)
    monkeypatch.setattr(InvokeAIArgs, "did_parse", False)
    InvokeAIArgs.parse_args()
    app = Starlette(routes=[Route("/api/ping", lambda request: PlainTextResponse("backend"))])
    mount_frontend(app, frontend_root)
    host = Starlette(routes=[Mount(prefix, app=app)]) if prefix else app
    with TestClient(host) as client:
        for path in ["/", "/projects/example"]:
            response = client.get(f"{prefix}{path}")
            assert response.status_code == 200
            assert response.text == "default frontend"
            assert response.headers["cache-control"] == "no-cache"
        assert client.get(f"{prefix}/assets/main.js").text == "console.log('default frontend')"
        favicon = client.get(f"{prefix}/static/docs/invoke-favicon-docs.svg")
        assert favicon.status_code == 200
        assert favicon.text == "<svg>docs favicon</svg>"
        assert client.get(f"{prefix}/static/missing.svg").status_code == 404
        assert client.get(f"{prefix}/api/ping").text == "backend"


def test_missing_default_bundle_preserves_docs(frontend_root: Path) -> None:
    (frontend_root / "dist").rename(frontend_root.parent / "old-dist")
    app = Starlette()
    with pytest.raises(RuntimeError, match="webv2"):
        mount_frontend(app, frontend_root)
    with TestClient(app) as client:
        assert client.get("/").status_code == 404
        assert client.get("/static/docs/invoke-favicon-docs.svg").text == "<svg>docs favicon</svg>"


def test_only_versioned_assets_are_immutable(frontend_root: Path) -> None:
    bundle = frontend_root / "dist"
    (bundle / "assets" / "main-DSnCNCAz.js").write_text("bundle")
    (bundle / "sw.js").write_text("worker")
    app = Starlette()
    mount_frontend(app, frontend_root)
    with TestClient(app) as client:
        for path in ["/", "/sw.js", "/assets/main.js", "/assets/missing-DSnCNCAz.js"]:
            response = client.get(path)
            assert response.headers["cache-control"] == "no-cache"
            assert client.get(path, headers={"If-None-Match": response.headers["etag"]}).status_code == 304
        chunk = client.get("/assets/main-DSnCNCAz.js")
        assert chunk.text == "bundle"
        assert chunk.headers["cache-control"] == "public, max-age=31536000, immutable"
