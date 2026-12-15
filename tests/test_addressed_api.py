"""API tests for the lecturer's per-message addressed marker."""

from __future__ import annotations

import uuid

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from backend.auth.auth import get_current_user
from backend.core import database
from backend.routes import messages as messages_routes


def _sid() -> str:
    return "addressed-" + uuid.uuid4().hex[:8]


def _app(*, authenticated: bool = True) -> FastAPI:
    app = FastAPI()
    app.include_router(messages_routes.router)
    if authenticated:
        app.dependency_overrides[get_current_user] = lambda: "admin"
    return app


async def _client(app: FastAPI) -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://t")


async def test_addressed_endpoint_requires_auth() -> None:
    async with await _client(_app(authenticated=False)) as client:
        response = await client.patch(
            "/api/sessions/S/messages/1/addressed", json={"addressed": True}
        )

    assert response.status_code == 401


async def test_addressed_endpoint_toggles_and_persists() -> None:
    session = _sid()
    await database.create_session(session)
    msg_id = await database.insert_message(session, "Hallo")
    from backend.models.models import MessageRow

    await database.update_message(
        MessageRow(
            id=msg_id,
            session_id=session,
            text="Hallo",
            type="Kommentar",
            is_spam=False,
            processed=True,
            retry_count=0,
        )
    )

    async with await _client(_app()) as client:
        enabled = await client.patch(
            f"/api/sessions/{session}/messages/{msg_id}/addressed",
            json={"addressed": True},
        )
        disabled = await client.patch(
            f"/api/sessions/{session}/messages/{msg_id}/addressed",
            json={"addressed": False},
        )

    assert enabled.status_code == 200
    assert enabled.json() == {"message_id": msg_id, "addressed": True}
    assert disabled.status_code == 200
    assert disabled.json() == {"message_id": msg_id, "addressed": False}


async def test_addressed_endpoint_returns_404_for_unknown_message() -> None:
    session = _sid()
    await database.create_session(session)

    async with await _client(_app()) as client:
        response = await client.patch(
            f"/api/sessions/{session}/messages/999999/addressed",
            json={"addressed": True},
        )

    assert response.status_code == 404
