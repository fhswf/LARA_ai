"""Shared web/frontend infrastructure for the FastAPI app.

Holds everything that serves or renders the browser frontend so that the
app module and the page routes can share it without introducing a
circular import.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"

templates = Jinja2Templates(directory=str(FRONTEND_DIR))


class NoCacheStaticFiles(StaticFiles):
    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp