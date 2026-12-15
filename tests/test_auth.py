"""Route and service tests for the lightweight lecturer auth (F1)."""

from __future__ import annotations

import os
from datetime import timedelta

import pytest
from fastapi import Depends, FastAPI, Response
from fastapi.exceptions import HTTPException
from httpx import ASGITransport, AsyncClient

from backend.auth import auth
from backend.routes import auth as auth_routes
from backend.routes import messages as messages_routes

app = FastAPI()
app.include_router(auth_routes.router)
app.include_router(messages_routes.router)


@app.get("/protected-stream")
async def protected_stream(_: str = Depends(auth.get_current_user_query)) -> Response:
    """Synthetic stand-in for the dashboard SSE stream's auth guard."""
    return Response(status_code=200)


def _hashed() -> str:
    return os.environ["ADMIN_PASSWORD_HASH"]


def test_verify_password_accepts_correct_password() -> None:
    assert auth.verify_password("secret", _hashed()) is True


def test_verify_password_rejects_wrong_password() -> None:
    assert auth.verify_password("wrong", _hashed()) is False


async def test_create_access_token_roundtrip_returns_username() -> None:
    token = auth.create_access_token("admin")

    assert await auth.get_current_user(token) == "admin"


async def test_get_current_user_rejects_tampered_token() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await auth.get_current_user("not-a-valid-jwt")

    assert exc_info.value.status_code == 401


async def test_get_current_user_rejects_expired_token() -> None:
    token = auth.create_access_token("admin", expires_delta=timedelta(minutes=-1))

    with pytest.raises(HTTPException) as exc_info:
        await auth.get_current_user(token)

    assert exc_info.value.status_code == 401


async def test_login_returns_bearer_token() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        resp = await client.post(
            "/api/auth/login", data={"username": "admin", "password": "secret"}
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"]
    assert await auth.get_current_user(body["access_token"]) == "admin"


async def test_login_with_wrong_password_returns_401() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        resp = await client.post(
            "/api/auth/login", data={"username": "admin", "password": "wrong"}
        )

    assert resp.status_code == 401


async def test_login_with_wrong_username_returns_401() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        resp = await client.post(
            "/api/auth/login", data={"username": "nobody", "password": "secret"}
        )

    assert resp.status_code == 401


async def test_create_session_requires_token() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        resp = await client.post("/api/sessions")

    assert resp.status_code == 401


async def test_create_session_with_token_returns_201() -> None:
    token = auth.create_access_token("admin")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        resp = await client.post(
            "/api/sessions", headers={"Authorization": f"Bearer {token}"}
        )

    assert resp.status_code == 201
    assert resp.json()["session_id"]


async def test_delete_session_requires_token() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        created = await client.post("/api/sessions")
        assert created.status_code == 401
        token = auth.create_access_token("admin")
        should_create = await client.post(
            "/api/sessions", headers={"Authorization": f"Bearer {token}"}
        )
        assert should_create.status_code == 201
        session_id = should_create.json()["session_id"]

        denied = await client.delete(f"/api/sessions/{session_id}")

        assert denied.status_code == 401

        cleanup = await client.delete(
            f"/api/sessions/{session_id}", headers={"Authorization": f"Bearer {token}"}
        )
        assert cleanup.status_code == 200


async def test_delete_session_with_token_returns_200() -> None:
    token = auth.create_access_token("admin")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        created = await client.post(
            "/api/sessions", headers={"Authorization": f"Bearer {token}"}
        )
        session_id = created.json()["session_id"]

        resp = await client.delete(
            f"/api/sessions/{session_id}", headers={"Authorization": f"Bearer {token}"}
        )

    assert resp.status_code == 200
    assert resp.json()["status"] == "session_deleted"


async def test_protected_stream_allows_valid_query_token() -> None:
    token = auth.create_access_token("admin")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        resp = await client.get("/protected-stream", params={"token": token})

    assert resp.status_code == 200


async def test_protected_stream_rejects_missing_token() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        resp = await client.get("/protected-stream")

    assert resp.status_code == 401