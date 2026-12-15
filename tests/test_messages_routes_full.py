"""Coverage for message creation and session deletion routes."""

from __future__ import annotations

import uuid

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from backend.auth.auth import get_current_user
from backend.core import database
from backend.routes import messages as messages_routes


def _sid() -> str:
    return "route-" + uuid.uuid4().hex[:8]


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(messages_routes.router)
    app.dependency_overrides[get_current_user] = lambda: "admin"
    return app


async def test_create_message_rejects_unknown_session() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=_app()), base_url="http://t"
    ) as client:
        response = await client.post(
            f"/api/sessions/{_sid()}/messages", json={"text": "Hallo"}
        )

    assert response.status_code == 404


async def test_create_message_rejects_trivial_spam() -> None:
    session = _sid()
    await database.create_session(session)

    async with AsyncClient(
        transport=ASGITransport(app=_app()), base_url="http://t"
    ) as client:
        response = await client.post(
            f"/api/sessions/{session}/messages", json={"text": "???"}
        )

    assert response.status_code == 400


async def test_create_message_accepts_valid_text() -> None:
    session = _sid()
    await database.create_session(session)

    async with AsyncClient(
        transport=ASGITransport(app=_app()), base_url="http://t"
    ) as client:
        response = await client.post(
            f"/api/sessions/{session}/messages", json={"text": "Eine echte Frage?"}
        )

    assert response.status_code == 201
    assert response.json()["text"] == "Eine echte Frage?"


async def test_end_session_rejects_unknown_session() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=_app()), base_url="http://t"
    ) as client:
        response = await client.delete(f"/api/sessions/{_sid()}")

    assert response.status_code == 404


async def test_end_session_deletes_and_broadcasts(monkeypatch) -> None:
    session = _sid()
    await database.create_session(session)
    broadcasts: list[dict] = []

    async def broadcast(item):
        broadcasts.append(item)

    monkeypatch.setattr(messages_routes.broadcaster, "broadcast", broadcast)

    async with AsyncClient(
        transport=ASGITransport(app=_app()), base_url="http://t"
    ) as client:
        response = await client.delete(f"/api/sessions/{session}")

    assert response.status_code == 200
    assert response.json()["status"] == "session_deleted"
    assert broadcasts == [{"session_ended": True, "session_id": session}]
    assert await database.session_exists(session) is False
