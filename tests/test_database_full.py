"""Additional database-layer coverage for CRUD and metadata paths."""

from __future__ import annotations

import uuid

import aiosqlite
import pytest

from backend.core import database
from backend.models.models import MessageRow


def _sid() -> str:
    return "db-" + uuid.uuid4().hex[:8]


async def test_connection_requires_init() -> None:
    db = database.Database()
    with pytest.raises(RuntimeError, match="not initialised"):
        _ = db.connection


async def test_get_db_returns_active_connection() -> None:
    connection = await database.get_db()
    assert connection is database.database.connection


async def test_addressed_migration_adds_column_to_old_schema(tmp_path) -> None:
    conn = await aiosqlite.connect(tmp_path / "old.db")
    try:
        await conn.execute(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, text TEXT)"
        )
        await conn.execute(
            "INSERT INTO messages (id, session_id, text) VALUES (1, 'S', 'Hallo')"
        )
        await database._ensure_message_columns(conn)
        cursor = await conn.execute("PRAGMA table_info(messages)")
        columns = {str(row[1]) for row in await cursor.fetchall()}
        cursor = await conn.execute("SELECT addressed FROM messages WHERE id = 1")
        value = await cursor.fetchone()
    finally:
        await conn.close()

    assert "addressed" in columns
    assert value[0] == 0


async def test_session_create_is_idempotent_and_exists() -> None:
    session = _sid()

    first = await database.create_session(session)
    second = await database.create_session(session)

    assert first
    assert second
    assert await database.session_exists(session) is True
    assert await database.session_exists(_sid()) is False


async def test_message_lifecycle_and_classified_samples() -> None:
    session = _sid()
    msg_id = await database.insert_message(session, "Hallo")

    unprocessed = {row["id"] for row in await database.get_unprocessed_messages()}
    assert msg_id in unprocessed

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

    samples = await database.get_classified_samples()
    assert (str(msg_id), "Hallo", session) in samples

    visible = await database.get_session_messages(session)
    assert [row["id"] for row in visible] == [msg_id]


async def test_cluster_and_summary_lifecycle() -> None:
    session = _sid()
    msg_id = await database.insert_message(session, "Hallo")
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
    cluster_id = await database.insert_cluster(session, 1, "Kommentar")
    summary_id = await database.insert_summary(cluster_id, session, "Kurz")
    await database.assign_cluster([msg_id], cluster_id)

    metadata = await database.fetch_session_metadata(session)
    assert [row["id"] for row in metadata["messages"]] == [msg_id]
    assert [row["id"] for row in metadata["clusters"]] == [cluster_id]
    assert metadata["summaries"] == [
        {
            "cluster_id": cluster_id,
            "session_id": session,
            "text": "Kurz",
            "created_at": metadata["summaries"][0]["created_at"],
        }
    ]
    assert summary_id

    await database.reset_session_clusters(session)
    metadata = await database.fetch_session_metadata(session)
    assert metadata["clusters"] == []
    assert metadata["summaries"] == []


async def test_fetch_metadata_includes_spam_and_empty_lookups() -> None:
    session = _sid()
    await database.create_session(session)
    msg_id = await database.insert_message(session, "Spam")
    await database.update_message(
        MessageRow(
            id=msg_id,
            session_id=session,
            text="Spam",
            type="Kommentar",
            is_spam=True,
            processed=True,
            retry_count=0,
        )
    )

    metadata = await database.fetch_session_metadata(session)
    assert metadata["messages"] == []
    assert [row["id"] for row in metadata["spam"]] == [msg_id]
    assert await database.get_messages_text_by_ids([]) == {}
    assert await database.get_vote_counts([]) == {}


async def test_get_messages_text_by_ids() -> None:
    session = _sid()
    msg_id = await database.insert_message(session, "Text")
    rows = await database.get_messages_text_by_ids([str(msg_id)])

    assert rows[str(msg_id)] == ("Text", session, None)


async def test_addressed_flag_persists_and_is_returned_in_metadata() -> None:
    session = _sid()
    msg_id = await database.insert_message(session, "Hallo")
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

    metadata = await database.fetch_session_metadata(session)
    assert metadata["messages"][0]["addressed"] is False

    assert await database.set_message_addressed(session, msg_id, True) is True
    metadata = await database.fetch_session_metadata(session)
    assert metadata["messages"][0]["addressed"] is True

    assert await database.set_message_addressed(session, msg_id, False) is True
    metadata = await database.fetch_session_metadata(session)
    assert metadata["messages"][0]["addressed"] is False


async def test_addressed_flag_rejects_wrong_session_and_hidden_messages() -> None:
    session = _sid()
    other = _sid()
    msg_id = await database.insert_message(session, "Hallo")

    assert await database.set_message_addressed(other, msg_id, True) is False
    assert await database.set_message_addressed(session, msg_id, True) is False

    await database.update_message(
        MessageRow(
            id=msg_id,
            session_id=session,
            text="Hallo",
            type="Kommentar",
            is_spam=True,
            processed=True,
            retry_count=0,
        )
    )
    assert await database.set_message_addressed(session, msg_id, True) is False


async def test_addressed_flag_survives_cluster_reassignment() -> None:
    session = _sid()
    msg_id = await database.insert_message(session, "Hallo")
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
    assert await database.set_message_addressed(session, msg_id, True) is True

    first_cluster = await database.insert_cluster(session, 1, "Kommentar")
    await database.assign_cluster([msg_id], first_cluster)
    second_cluster = await database.insert_cluster(session, 1, "Kommentar")
    await database.assign_cluster([msg_id], second_cluster)

    metadata = await database.fetch_session_metadata(session)
    assert metadata["messages"][0]["addressed"] is True
