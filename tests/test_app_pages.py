"""App lifespan, page routes, and static-file behavior."""

from __future__ import annotations

import asyncio
import uuid

from httpx import ASGITransport, AsyncClient
from sse_starlette.sse import EventSourceResponse

from backend import main
from backend.core import database
from backend.routes import pages
from backend.services import sse


def _sid() -> str:
    return "page-" + uuid.uuid4().hex[:8]


async def test_lifespan_starts_and_stops_scheduler(monkeypatch) -> None:
    events: list[str] = []

    class _Scheduler:
        async def run(self, stop_event: asyncio.Event) -> None:
            events.append("started")
            await stop_event.wait()
            events.append("stopped")

    async def _init() -> None:
        events.append("init")

    async def _close() -> None:
        events.append("closed")

    monkeypatch.setattr(main, "BatchScheduler", _Scheduler)
    monkeypatch.setattr(main, "init_db", _init)
    monkeypatch.setattr(main, "close_db", _close)

    async with main.lifespan(main.app):
        await asyncio.sleep(0)
        assert "started" in events

    assert events == ["init", "started", "stopped", "closed"]


async def test_lifespan_logs_scheduler_shutdown_failure(monkeypatch) -> None:
    closed: list[bool] = []

    class _FailingScheduler:
        async def run(self, stop_event: asyncio.Event) -> None:
            raise RuntimeError("scheduler boom")

    async def _init() -> None:
        return None

    async def _close() -> None:
        closed.append(True)

    monkeypatch.setattr(main, "BatchScheduler", _FailingScheduler)
    monkeypatch.setattr(main, "init_db", _init)
    monkeypatch.setattr(main, "close_db", _close)

    async with main.lifespan(main.app):
        pass

    assert closed == [True]


async def test_static_index_gets_no_cache_header() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="http://t"
    ) as client:
        response = await client.get("/")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"


async def test_chat_page_renders_existing_session() -> None:
    session_id = _sid()
    await database.create_session(session_id)

    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="http://t"
    ) as client:
        response = await client.get(f"/s/{session_id}")

    assert response.status_code == 200
    assert "chat.js" in response.text


async def test_chat_page_returns_404_for_unknown_session() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="http://t"
    ) as client:
        response = await client.get(f"/s/{_sid()}")

    assert response.status_code == 404


async def test_stream_routes_return_event_source_responses() -> None:
    try:
        student = await pages.stream("S1")
        dashboard = await pages.dashboard_stream("S1", current_user="admin")

        assert isinstance(student, EventSourceResponse)
        assert isinstance(dashboard, EventSourceResponse)
    finally:
        sse.broadcaster._queues.clear()
