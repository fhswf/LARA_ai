"""Tests for golden-run runner helpers (SSE parsing and app environment)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import aiosqlite
import pytest

from evaluation.golden_run.runner import (
    SSEParser,
    build_app_env,
    fetch_snapshot,
    main,
    read_env_file,
    sha256_file,
    wait_for_processed,
)


def test_sse_parser_dispatches_event_and_json_data() -> None:
    parser = SSEParser()

    assert parser.feed_line('event: dashboard_update') is None
    assert parser.feed_line('data: {"session_id": "abc"}') is None
    event = parser.feed_line("")

    assert event == {
        "event": "dashboard_update",
        "data": {"session_id": "abc"},
    }


def test_sse_parser_joins_multiline_data() -> None:
    parser = SSEParser()
    parser.feed_line("event: message")
    parser.feed_line('data: {"id": 1,')
    parser.feed_line('data:  "text": "hallo"}')

    event = parser.feed_line("")

    assert event == {"event": "message", "data": {"id": 1, "text": "hallo"}}


def test_sse_parser_ignores_comments_and_blank_frames() -> None:
    parser = SSEParser()

    assert parser.feed_line(": keep-alive") is None
    assert parser.feed_line("") is None
    assert parser.feed_line("event: ping") is None
    assert parser.feed_line("") is None


def test_sse_parser_keeps_non_json_data() -> None:
    parser = SSEParser()
    parser.feed_line("event: plain")
    parser.feed_line("data: hello world")

    event = parser.feed_line("")

    assert event == {"event": "plain", "data": "hello world"}


def test_sse_parser_handles_crlf_and_missing_event_name() -> None:
    parser = SSEParser()
    parser.feed_line("data: 42\r")
    event = parser.feed_line("\r")

    assert event == {"event": "message", "data": 42}


def test_read_env_file_ignores_comments_and_strips_quotes(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "PLAIN=value\n"
        "QUOTED=\"hello world\"\n"
        "SINGLE='x'\n"
        "\n"
        "NO_EQUALS\n",
        encoding="utf-8",
    )

    values = read_env_file(env_file)

    assert values == {"PLAIN": "value", "QUOTED": "hello world", "SINGLE": "x"}


def test_build_app_env_overrides_database_and_auth(tmp_path: Path) -> None:
    base = {"PATH": "/bin", "DATABASE_URL": "old.db", "ADMIN_USERNAME": "old"}

    env = build_app_env(
        base,
        database_path=tmp_path / "golden.db",
        username="golden",
        password_hash="$2b$hash",
        jwt_secret="secret",
        port=8123,
    )

    assert env["PATH"] == "/bin"
    assert env["DATABASE_URL"] == str(tmp_path / "golden.db")
    assert env["ADMIN_USERNAME"] == "golden"
    assert env["ADMIN_PASSWORD_HASH"] == "$2b$hash"
    assert env["JWT_SECRET_KEY"] == "secret"
    assert env["HOST"] == "127.0.0.1"
    assert env["PORT"] == "8123"
    assert env["RELOAD"] == "0"
    assert base["DATABASE_URL"] == "old.db"


def test_sha256_file_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_text("hallo", encoding="utf-8")

    first = sha256_file(path)
    second = sha256_file(path)

    assert first == second
    assert len(first) == 64


def test_main_validate_only_rejects_invalid_dataset(
    tmp_path: Path, capsys
) -> None:
    path = tmp_path / "invalid.json"
    path.write_text('{"session_id": ""}', encoding="utf-8")

    exit_code = main(["--validate-only", str(path)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Dataset validation failed" in captured.err


@pytest.mark.asyncio
async def test_wait_for_processed_records_first_seen_timestamps(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "golden.db"
    async with aiosqlite.connect(database_path) as db:
        await db.execute(
            "CREATE TABLE messages ("
            "id INTEGER PRIMARY KEY, text TEXT, type TEXT, is_spam INTEGER, "
            "processed INTEGER, retry_count INTEGER, cluster_id INTEGER)"
        )
        await db.executemany(
            "INSERT INTO messages "
            "(id, text, type, is_spam, processed, retry_count, cluster_id) "
            "VALUES (?, ?, NULL, 0, 0, 0, NULL)",
            [(1, "eins"), (2, "zwei")],
        )
        await db.commit()

    task = asyncio.create_task(
        wait_for_processed(database_path, {1, 2}, timeout=2.0, poll_interval=0.01)
    )
    await asyncio.sleep(0.05)
    async with aiosqlite.connect(database_path) as db:
        await db.execute("UPDATE messages SET processed = 1 WHERE id = 1")
        await db.commit()
    await asyncio.sleep(0.05)
    async with aiosqlite.connect(database_path) as db:
        await db.execute("UPDATE messages SET processed = 1 WHERE id = 2")
        await db.commit()

    rows, first_seen = await task

    assert rows[1]["processed"] == 1
    assert rows[2]["processed"] == 1
    assert set(first_seen) == {1, 2}
    assert first_seen[1] <= first_seen[2]


@pytest.mark.asyncio
async def test_fetch_snapshot_exposes_db_id(tmp_path: Path) -> None:
    database_path = tmp_path / "golden.db"
    async with aiosqlite.connect(database_path) as db:
        await db.executescript(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL,
                text TEXT NOT NULL,
                type TEXT,
                is_spam INTEGER DEFAULT 0,
                processed INTEGER DEFAULT 0,
                retry_count INTEGER DEFAULT 0,
                cluster_id INTEGER
            );
            CREATE TABLE clusters (
                id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL,
                message_count INTEGER NOT NULL,
                type TEXT,
                created_at TEXT
            );
            CREATE TABLE summaries (
                id INTEGER PRIMARY KEY,
                cluster_id INTEGER NOT NULL,
                session_id TEXT NOT NULL,
                text TEXT,
                created_at TEXT
            );
            CREATE TABLE votes (
                message_id INTEGER NOT NULL,
                client_token TEXT NOT NULL,
                created_at TEXT,
                PRIMARY KEY (message_id, client_token)
            );
            """
        )
        await db.execute(
            "INSERT INTO messages "
            "(id, session_id, text, type, is_spam, processed, cluster_id) "
            "VALUES (1, 'session', 'Hallo', 'Frage', 0, 1, 7)"
        )
        await db.execute(
            "INSERT INTO clusters "
            "(id, session_id, message_count, type, created_at) "
            "VALUES (7, 'session', 1, 'Frage', '2026-10-25')"
        )
        await db.commit()

    snapshot = await fetch_snapshot(
        database_path=database_path,
        app_session_id="session",
        id_map={"B20_001": 1},
        batch_durations_seconds=[],
        dashboard_events=0,
        errors=[],
    )

    assert snapshot["all_messages"][0]["db_id"] == 1
    assert snapshot["all_messages"][0]["dataset_id"] == "B20_001"
    assert snapshot["dashboard_message_ids"] == [1]
