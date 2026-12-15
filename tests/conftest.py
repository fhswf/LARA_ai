"""Shared pytest fixtures for offline backend tests.

DATABASE_URL must be pointed at a temp file BEFORE backend.database is
imported (it reads the env var at module load), and the auth credentials
must be present BEFORE backend.auth is imported (fail-fast on missing
values). This module therefore sets these env vars first and imports
backend modules afterwards.
"""

from __future__ import annotations

import os
import tempfile

os.environ["DATABASE_URL"] = os.path.join(
    tempfile.gettempdir(), "masterarbeit_feedback_test.db"
)

import bcrypt

os.environ["ADMIN_USERNAME"] = "admin"
os.environ["ADMIN_PASSWORD_HASH"] = bcrypt.hashpw(
    b"secret", bcrypt.gensalt()
).decode()
os.environ["JWT_SECRET_KEY"] = "test-secret-key-for-offline-tests"

import pytest_asyncio

from backend.core import database


@pytest_asyncio.fixture(scope="session", autouse=True)
async def _db_session():
    """Create the schema once for the whole run; drop the connection at the end."""
    await database.init_db()
    yield
    await database.close_db()