import os
import re
from pathlib import Path

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope


class FrontendStaticFiles(StaticFiles):
    def file_response(
        self, full_path: str | os.PathLike[str], stat_result: os.stat_result, scope: Scope, status_code: int = 200
    ) -> Response:
        response = super().file_response(full_path, stat_result, scope, status_code)
        # Match the resolved bundle file. A missing chunk URL can fall back to index.html.
        path = Path(full_path)
        hashed = (
            self.html and path.parent.name == "assets" and re.search(r"-[a-zA-Z0-9_-]{8}\.[a-zA-Z0-9]+$", path.name)
        )
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable" if hashed else "no-cache"
        return response

    async def get_response(self, path: str, scope: Scope) -> Response:
        """
        Override get_response to implement SPA routing.

        When a file is not found and html mode is enabled, serve index.html instead of raising a 404.
        This allows client-side routing to work correctly in SPAs.
        """
        try:
            return await super().get_response(path, scope)
        except HTTPException as exc:
            # If the file is not found (404) and html mode is enabled, serve index.html
            # This allows client-side routing to handle the path
            if exc.status_code == 404 and self.html:
                return await super().get_response("index.html", scope)
            raise


def mount_frontend(app: Starlette, frontend_root: Path) -> None:
    """Mount shared documentation assets before the UI's catch-all SPA route."""
    app.mount("/static", FrontendStaticFiles(directory=frontend_root / "static"), name="static")
    app.mount("/", FrontendStaticFiles(directory=frontend_root / "dist", html=True), name="ui")
