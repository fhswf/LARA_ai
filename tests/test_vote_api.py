"""Route tests for POST /api/sessions/{sid}/messages/{mid}/vote."""

from __future__ import annotations

import uuid

from fastapi import FastAPI
from helpers import create_visible_message
from httpx import ASGITransport, AsyncClient

from backend.core import database
from backend.routes.messages import router

app = FastAPI()
app.include_router(router)


def _sid() -> str:
    return "sess-" + uuid.uuid4().hex[:8]


async def _post_vote(
    client: AsyncClient, session_id: str, message_id: int, token: str
) -> object:
    return await client.post(
        f"/api/sessions/{session_id}/messages/{message_id}/vote",
        headers={"X-Client-Token": token},
    )


async def test_vote_on_visible_message_returns_201() -> None:
    session = _sid()
    msg_id = await create_visible_message(session, "Hallo")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        resp = await _post_vote(client, session, msg_id, "tok-1")

    assert resp.status_code == 201
    assert resp.json()["message_id"] == msg_id
    assert resp.json()["upvotes"] == 1


async def test_duplicate_vote_returns_200_not_500() -> None:
    session = _sid()
    msg_id = await create_visible_message(session, "Hallo")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        first = await _post_vote(client, session, msg_id, "tok-1")
        second = await _post_vote(client, session, msg_id, "tok-1")

    assert first.status_code == 201
    assert second.status_code == 200
    assert await database.get_vote_counts([msg_id]) == {msg_id: 1}


async def test_vote_on_unprocessed_message_returns_404() -> None:
    session = _sid()
    msg_id = await database.insert_message(session, "noch nicht klassifiziert")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        resp = await _post_vote(client, session, msg_id, "tok-1")

    assert resp.status_code == 404
    assert await database.get_vote_counts([msg_id]) == {msg_id: 0}


async def test_vote_on_message_of_other_session_returns_404() -> None:
    s1 = _sid()
    s2 = _sid()
    await database.create_session(s2)
    msg_id = await create_visible_message(s1, "In Session 1")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        resp = await _post_vote(client, s2, msg_id, "tok-1")

    assert resp.status_code == 404


async def test_vote_without_token_header_returns_400() -> None:
    session = _sid()
    msg_id = await create_visible_message(session, "Hallo")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        resp = await client.post(f"/api/sessions/{session}/messages/{msg_id}/vote")

    assert resp.status_code == 400
    assert await database.get_vote_counts([msg_id]) == {msg_id: 0}


async def test_same_token_can_vote_on_two_different_messages() -> None:
    session = _sid()
    a = await create_visible_message(session, "a")
    b = await create_visible_message(session, "b")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        ra = await _post_vote(client, session, a, "tok-1")
        rb = await _post_vote(client, session, b, "tok-1")

    assert ra.status_code == 201
    assert rb.status_code == 201
    assert await database.get_vote_counts([a, b]) == {a: 1, b: 1}