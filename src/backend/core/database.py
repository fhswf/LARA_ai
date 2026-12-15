from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import aiosqlite

from backend.core.config import settings
from backend.models.models import MessageRow

_schema_sql = """
CREATE TABLE IF NOT EXISTS sessions (
    id         TEXT    PRIMARY KEY,
    created_at TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT    NOT NULL,
    text        TEXT    NOT NULL,
    created_at  TEXT    NOT NULL,
    type        TEXT    DEFAULT NULL,
    is_spam     INTEGER DEFAULT 0,
    processed   INTEGER DEFAULT 0,
    retry_count INTEGER NOT NULL DEFAULT 0,
    cluster_id  INTEGER   DEFAULT NULL,
    addressed   INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS clusters (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT    NOT NULL,
    message_count INTEGER NOT NULL,
    type          TEXT    NOT NULL,
    created_at    TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS summaries (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id INTEGER NOT NULL,
    session_id TEXT    NOT NULL,
    text       TEXT    NOT NULL,
    created_at TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS votes (
    message_id   INTEGER NOT NULL,
    client_token TEXT    NOT NULL,
    created_at   TEXT    NOT NULL,
    PRIMARY KEY (message_id, client_token),
    FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE
);
"""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


async def _ensure_message_columns(db: aiosqlite.Connection) -> None:
    """Add columns introduced after the original schema to existing databases."""
    cursor = await db.execute("PRAGMA table_info(messages)")
    columns = {str(row[1]) for row in await cursor.fetchall()}
    if "addressed" not in columns:
        await db.execute(
            "ALTER TABLE messages ADD COLUMN addressed INTEGER NOT NULL DEFAULT 0"
        )


class Database:
    """Async SQLite database layer.

    Owns the single aiosqlite connection and exposes all persistence
    operations as methods. The batch scheduler is the only writer of
    classification/clustering state; the HTTP layer performs the quick
    insert/select/delete operations.
    """

    def __init__(self) -> None:
        self._db: aiosqlite.Connection | None = None

    @property
    def connection(self) -> aiosqlite.Connection:
        """Return the active connection or raise if not initialised."""
        if self._db is None:
            raise RuntimeError("Database not initialised. Call init() first.")
        return self._db

    async def init(self) -> None:
        """Create the database connection and ensure the schema exists."""
        db = await aiosqlite.connect(settings.database_url)
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA journal_mode=WAL")
        await db.execute("PRAGMA foreign_keys=ON")
        await db.executescript(_schema_sql)
        await _ensure_message_columns(db)
        await db.commit()
        self._db = db

    async def close(self) -> None:
        """Close the database connection."""
        if self._db is not None:
            await self._db.close()
            self._db = None

    async def create_session(self, session_id: str) -> str:
        """Register a new session (idempotent) and return the stored created_at."""
        created_at = _now_iso()
        db = self.connection
        await db.execute(
            "INSERT OR IGNORE INTO sessions (id, created_at) VALUES (?, ?)",
            (session_id, created_at),
        )
        await db.commit()
        return created_at

    async def session_exists(self, session_id: str) -> bool:
        """Return whether the session has been registered."""
        db = self.connection
        cursor = await db.execute(
            "SELECT 1 FROM sessions WHERE id = ?",
            (session_id,),
        )
        return (await cursor.fetchone()) is not None

    async def delete_session(self, session_id: str) -> None:
        """Hard-delete all data belonging to a session, including its session row."""
        db = self.connection
        await db.execute("DELETE FROM summaries WHERE session_id = ?", (session_id,))
        await db.execute("DELETE FROM clusters WHERE session_id = ?", (session_id,))
        await db.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        await db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        await db.commit()

    async def insert_message(self, session_id: str, text: str) -> int:
        """Insert a raw message and return its row id."""
        db = self.connection
        cursor = await db.execute(
            "INSERT INTO messages (session_id, text, created_at) VALUES (?, ?, ?)",
            (session_id, text, _now_iso()),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def get_unprocessed_messages(self) -> list[dict]:
        """Fetch all messages where processed = 0."""
        db = self.connection
        cursor = await db.execute(
            "SELECT id, session_id, text, type, is_spam, processed, retry_count \
             FROM messages WHERE processed = 0"
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def update_message(self, msg: MessageRow) -> None:
        """Persist the classification/retry state of a single message."""
        db = self.connection
        await db.execute(
            "UPDATE messages SET type = ?, is_spam = ?, processed = ?, retry_count = ? \
             WHERE id = ?",
            (msg.type, int(msg.is_spam), int(msg.processed), msg.retry_count, msg.id),
        )
        await db.commit()

    async def get_classified_samples(self) -> list[tuple[str, str, str]]:
        """Fetch (id, text, session_id) of successfully classified non-spam messages."""
        db = self.connection
        cursor = await db.execute(
            "SELECT id, session_id, text FROM messages \
             WHERE processed = 1 AND is_spam = 0 AND type != 'Unklassifiziert'"
        )
        rows = await cursor.fetchall()
        return [(str(row["id"]), row["text"], row["session_id"]) for row in rows]

    async def get_session_messages(self, session_id: str) -> list[dict]:
        """Fetch classified non-spam history for the student chat, oldest first."""
        db = self.connection
        cursor = await db.execute(
            "SELECT m.id, m.text, m.type, m.created_at, COUNT(v.client_token) AS upvotes \
             FROM messages m \
             LEFT JOIN votes v ON v.message_id = m.id \
             WHERE m.session_id = ? AND m.processed = 1 AND m.is_spam = 0 AND m.type != 'Unklassifiziert' \
             GROUP BY m.id \
             ORDER BY m.id",
            (session_id,),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def set_message_addressed(
        self,
        session_id: str,
        message_id: int,
        addressed: bool,
    ) -> bool:
        """Set the lecturer's addressed flag on a visible, non-spam message."""
        db = self.connection
        cursor = await db.execute(
            "UPDATE messages SET addressed = ? "
            "WHERE id = ? AND session_id = ? AND processed = 1 "
            "AND is_spam = 0 AND type != 'Unklassifiziert'",
            (int(addressed), int(message_id), session_id),
        )
        await db.commit()
        return cursor.rowcount > 0

    async def insert_vote(self, message_id: int, client_token: str) -> bool:
        """Record one anonymous upvote; return True if newly inserted.

        The composite primary key (message_id, client_token) rejects a duplicate
        vote from the same client, which surfaces as an IntegrityError. We roll
        back and report "not inserted" instead of failing the request (F15).
        """
        db = self.connection
        try:
            await db.execute(
                "INSERT INTO votes (message_id, client_token, created_at) VALUES (?, ?, ?)",
                (int(message_id), client_token, _now_iso()),
            )
            await db.commit()
            return True
        except sqlite3.IntegrityError:
            await db.rollback()
            return False

    async def get_vote_counts(self, message_ids: list[int]) -> dict[int, int]:
        """Count upvotes per message id; ids without votes map to 0."""
        ids = [int(i) for i in message_ids]
        if not ids:
            return {}
        db = self.connection
        placeholders = ",".join("?" * len(ids))
        cursor = await db.execute(
            f"SELECT message_id, COUNT(*) AS c FROM votes \
             WHERE message_id IN ({placeholders}) GROUP BY message_id",
            ids,
        )
        rows = await cursor.fetchall()
        counts = {int(row["message_id"]): int(row["c"]) for row in rows}
        return {i: counts.get(i, 0) for i in ids}

    async def get_all_upvote_counts(self) -> dict[str, dict[int, int]]:
        """Return per-session upvote counts keyed by message id, for vote_sync broadcasts."""
        db = self.connection
        cursor = await db.execute(
            "SELECT m.session_id, v.message_id, COUNT(*) AS c \
             FROM votes v JOIN messages m ON m.id = v.message_id \
             GROUP BY m.session_id, v.message_id"
        )
        rows = await cursor.fetchall()
        counts: dict[str, dict[int, int]] = {}
        for row in rows:
            counts.setdefault(row["session_id"], {})[int(row["message_id"])] = int(row["c"])
        return counts

    async def insert_cluster(self, session_id: str, message_count: int, cluster_type: str) -> int:
        """Create a cluster metadata row and return its id."""
        db = self.connection
        cursor = await db.execute(
            "INSERT INTO clusters (session_id, message_count, type, created_at) VALUES (?, ?, ?, ?)",
            (session_id, message_count, cluster_type, _now_iso()),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def insert_summary(self, cluster_id: int, session_id: str, text: str) -> int:
        """Create a summary row and return its id."""
        db = self.connection
        cursor = await db.execute(
            "INSERT INTO summaries (cluster_id, session_id, text, created_at) VALUES (?, ?, ?, ?)",
            (cluster_id, session_id, text, _now_iso()),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def reset_session_clusters(self, session_id: str) -> None:
        """Remove the session's cluster/summary rows so fresh ones replace stale state."""
        db = self.connection
        await db.execute("DELETE FROM summaries WHERE session_id = ?", (session_id,))
        await db.execute("DELETE FROM clusters WHERE session_id = ?", (session_id,))
        await db.commit()

    async def assign_cluster(self, msg_ids: list[int], cluster_id: int) -> None:
        """Attach messages to a cluster and keep them marked as processed."""
        db = self.connection
        placeholders = ",".join("?" * len(msg_ids))
        await db.execute(
            f"UPDATE messages SET cluster_id = ?, processed = 1 WHERE id IN ({placeholders})",
            [cluster_id, *msg_ids],
        )
        await db.commit()

    async def get_messages_text_by_ids(self, ids: list[str]) -> dict[str, tuple[str, str, str]]:
        """Fetch (text, session_id, type) keyed by message id for clustering/summarization."""
        if not ids:
            return {}
        db = self.connection
        placeholders = ",".join("?" * len(ids))
        cursor = await db.execute(
            f"SELECT id, session_id, text, type FROM messages WHERE id IN ({placeholders})",
            list(ids),
        )
        rows = await cursor.fetchall()
        return {str(row["id"]): (row["text"], row["session_id"], row["type"]) for row in rows}

    async def fetch_session_metadata(self, session_id: str) -> dict:
        """Fetch the full dashboard state: valid messages, clusters, summaries, spam."""
        db = self.connection
        messages = await (await db.execute(
            "SELECT m.id, m.session_id, m.text, m.type, m.is_spam, m.cluster_id, "
            "m.addressed, COUNT(v.client_token) AS upvotes "
            "FROM messages m LEFT JOIN votes v ON v.message_id = m.id "
            "WHERE m.session_id = ? AND m.processed = 1 AND m.is_spam = 0 "
            "AND m.type != 'Unklassifiziert' "
            "GROUP BY m.id "
            "ORDER BY m.id",
            (session_id,),
        )).fetchall()
        clusters = await (await db.execute(
            "SELECT id, session_id, message_count, type, created_at FROM clusters \
             WHERE session_id = ? ORDER BY id",
            (session_id,),
        )).fetchall()
        summaries = await (await db.execute(
            "SELECT cluster_id, session_id, text, created_at FROM summaries \
             WHERE session_id = ? ORDER BY id",
            (session_id,),
        )).fetchall()
        spam = await (await db.execute(
            "SELECT id, session_id, text, type FROM messages \
             WHERE session_id = ? AND is_spam = 1 ORDER BY id",
            (session_id,),
        )).fetchall()
        return {
            "session_id": session_id,
            "messages": [
                {**dict(row), "addressed": bool(row["addressed"])}
                for row in messages
            ],
            "clusters": [dict(row) for row in clusters],
            "summaries": [dict(row) for row in summaries],
            "spam": [dict(row) for row in spam],
        }


database = Database()


async def init_db() -> None:
    """Create the database connection and ensure the schema exists."""
    await database.init()


async def close_db() -> None:
    """Close the database connection."""
    await database.close()


async def get_db() -> aiosqlite.Connection:
    """Return the active database connection."""
    return database.connection


async def create_session(session_id: str) -> str:
    """Register a new session (idempotent) and return the stored created_at."""
    return await database.create_session(session_id)


async def session_exists(session_id: str) -> bool:
    """Return whether the session has been registered."""
    return await database.session_exists(session_id)


async def delete_session(session_id: str) -> None:
    """Hard-delete all data belonging to a session, including its session row."""
    await database.delete_session(session_id)


async def insert_message(session_id: str, text: str) -> int:
    """Insert a raw message and return its row id."""
    return await database.insert_message(session_id, text)


async def get_unprocessed_messages() -> list[dict]:
    """Fetch all messages where processed = 0."""
    return await database.get_unprocessed_messages()


async def update_message(msg: MessageRow) -> None:
    """Persist the classification/retry state of a single message."""
    await database.update_message(msg)


async def get_classified_samples() -> list[tuple[str, str, str]]:
    """Fetch (id, text, session_id) of successfully classified non-spam messages."""
    return await database.get_classified_samples()


async def get_session_messages(session_id: str) -> list[dict]:
    """Fetch classified non-spam history for the student chat, oldest first."""
    return await database.get_session_messages(session_id)


async def set_message_addressed(
    session_id: str,
    message_id: int,
    addressed: bool,
) -> bool:
    """Set the lecturer's addressed flag on a visible message."""
    return await database.set_message_addressed(session_id, message_id, addressed)


async def insert_vote(message_id: int, client_token: str) -> bool:
    """Record one anonymous upvote; return True if newly inserted."""
    return await database.insert_vote(message_id, client_token)


async def get_vote_counts(message_ids: list[int]) -> dict[int, int]:
    """Count upvotes per message id; ids without votes map to 0."""
    return await database.get_vote_counts(message_ids)


async def get_all_upvote_counts() -> dict[str, dict[int, int]]:
    """Return per-session upvote counts keyed by message id, for vote_sync broadcasts."""
    return await database.get_all_upvote_counts()


async def insert_cluster(session_id: str, message_count: int, cluster_type: str) -> int:
    """Create a cluster metadata row and return its id."""
    return await database.insert_cluster(session_id, message_count, cluster_type)


async def insert_summary(cluster_id: int, session_id: str, text: str) -> int:
    """Create a summary row and return its id."""
    return await database.insert_summary(cluster_id, session_id, text)


async def reset_session_clusters(session_id: str) -> None:
    """Remove the session's cluster/summary rows so fresh ones replace stale state."""
    await database.reset_session_clusters(session_id)


async def assign_cluster(msg_ids: list[int], cluster_id: int) -> None:
    """Attach messages to a cluster and keep them marked as processed."""
    await database.assign_cluster(msg_ids, cluster_id)


async def get_messages_text_by_ids(ids: list[str]) -> dict[str, tuple[str, str, str]]:
    """Fetch (text, session_id, type) keyed by message id for clustering/summarization."""
    return await database.get_messages_text_by_ids(ids)


async def fetch_session_metadata(session_id: str) -> dict:
    """Fetch the full dashboard state: valid messages, clusters, summaries, spam."""
    return await database.fetch_session_metadata(session_id)