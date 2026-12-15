"""Lightweight stateless JWT auth for the lecturer dashboard (F1).

Credentials live in environment variables only (no user database):
ADMIN_USERNAME, ADMIN_PASSWORD_HASH (a bcrypt hash, never plaintext) and
JWT_SECRET_KEY. Missing hashes/secrets make the Settings class fail fast
at import time so a misconfigured deployment cannot silently accept logins.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from backend.core.config import settings

ADMIN_USERNAME = settings.admin_username
ADMIN_PASSWORD_HASH = settings.admin_password_hash
JWT_SECRET_KEY = settings.jwt_secret_key
ALGORITHM = settings.jwt_algorithm
ACCESS_TOKEN_EXPIRE_MINUTES = settings.jwt_access_token_expire_minutes

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Compare a plaintext password against a bcrypt hash.

    Malformed hashes fail closed (False) instead of raising, so logins with
    a broken ADMIN_PASSWORD_HASH are rejected, not crashed.
    """
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"), password_hash.encode("utf-8")
        )
    except ValueError:
        return False


def create_access_token(
    subject: str,
    expires_delta: timedelta = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
) -> str:
    """Create a short-lived HS256 JWT whose ``sub`` is the lecturer username."""
    now = datetime.now(UTC)
    payload = {"sub": subject, "iat": now, "exp": now + expires_delta}
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=ALGORITHM)


def _decode_and_verify(token: str) -> str:
    """Decode and validate the JWT; return the subject or raise 401."""
    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[ALGORITHM])
    except jwt.PyJWTError as exc:
        raise credentials_error from exc
    if payload.get("sub") != ADMIN_USERNAME:
        raise credentials_error
    return ADMIN_USERNAME


async def get_current_user(token: str = Depends(oauth2_scheme)) -> str:
    """Dependency for routes protected via the Authorization header."""
    return _decode_and_verify(token)


async def get_current_user_query(token: str | None = None) -> str:
    """Dependency for SSE streams (EventSource cannot send headers)."""
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )
    return _decode_and_verify(token)