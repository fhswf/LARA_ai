"""Entrypoint for running the Live Feedback API from the project root."""

from __future__ import annotations

import uvicorn

from backend.core.config import settings


def main() -> None:
    """Start the FastAPI application with uvicorn."""
    uvicorn.run(
        "src.backend.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
    )


if __name__ == "__main__":
    main()