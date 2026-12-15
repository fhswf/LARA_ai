"""Additional auth and Settings validation edge cases."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from backend.auth import auth
from backend.core.config import Settings


def test_verify_password_rejects_malformed_hash() -> None:
    assert auth.verify_password("secret", "not-a-bcrypt-hash") is False


async def test_decode_rejects_wrong_subject() -> None:
    token = auth.create_access_token("someone-else")

    with pytest.raises(HTTPException) as exc_info:
        await auth.get_current_user(token)

    assert exc_info.value.status_code == 401


async def test_query_auth_requires_token_and_accepts_valid_token() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await auth.get_current_user_query(None)
    assert exc_info.value.status_code == 401

    token = auth.create_access_token("admin")
    assert await auth.get_current_user_query(token) == "admin"


def _settings(**overrides) -> Settings:
    values = {
        "admin_password_hash": "$2b$valid",
        "jwt_secret_key": "secret",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_settings_rejects_empty_admin_hash() -> None:
    with pytest.raises(RuntimeError, match="ADMIN_PASSWORD_HASH"):
        _settings(admin_password_hash="")


def test_settings_rejects_invalid_admin_hash() -> None:
    with pytest.raises(RuntimeError, match="bcrypt hash"):
        _settings(admin_password_hash="plaintext")


def test_settings_rejects_empty_jwt_secret() -> None:
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        _settings(jwt_secret_key="")
