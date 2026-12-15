from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator

from backend.core.config import settings
from backend.core.database import fetch_session_metadata
from backend.models.models import MessageRow
from backend.services.clustering import rank_state_clusters

logger = logging.getLogger(__name__)

BroadcastItem = MessageRow | dict


class MessageBroadcaster:
    """Fan-out broadcaster: one writer, many SSE readers."""

    def __init__(self) -> None:
        self._queues: list[asyncio.Queue[BroadcastItem | None]] = []

    def subscribe(self) -> asyncio.Queue[BroadcastItem | None]:
        """Create and register a new subscriber queue (bounded)."""
        q: asyncio.Queue[BroadcastItem | None] = asyncio.Queue(
            maxsize=settings.sse_broadcast_queue_maxsize
        )
        self._queues.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[BroadcastItem | None]) -> None:
        """Remove a subscriber queue."""
        self._queues = [queue for queue in self._queues if queue is not q]

    async def broadcast(self, item: BroadcastItem) -> None:
        """Send a message (row or snapshot dict) to all active subscribers."""
        dead: list[asyncio.Queue[BroadcastItem | None]] = []
        for q in self._queues:
            try:
                await q.put(item)
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            self._queues = [queue for queue in self._queues if queue is not q]


broadcaster = MessageBroadcaster()


def _message_event(msg: MessageRow) -> dict:
    """Build the SSE dict (event: message) for a single classified message."""
    return {
        "event": "message",
        "data": json.dumps(
            {
                "id": msg.id,
                "session_id": msg.session_id,
                "text": msg.text,
                "type": msg.type,
                "is_spam": msg.is_spam,
            }
        ),
    }


def _matches_session(session_id: str | None, value: str) -> bool:
    return session_id is None or value == session_id


async def event_generator(
    queue: asyncio.Queue[BroadcastItem | None],
    session_id: str | None = None,
) -> AsyncGenerator[dict]:
    """Student stream: yield per-message events and session_ended signals."""
    try:
        while True:
            item: BroadcastItem | None = await queue.get()
            if item is None:
                break
            if isinstance(item, MessageRow):
                if not _matches_session(session_id, item.session_id):
                    continue
                yield _message_event(item)
            elif isinstance(item, dict) and item.get("session_ended"):
                ended_sid = item.get("session_id")
                if isinstance(ended_sid, str) and _matches_session(session_id, ended_sid):
                    yield {"event": "session_ended", "data": json.dumps(item)}
            elif isinstance(item, dict) and item.get("event") == "vote_sync":
                vote_sid = item.get("session_id")
                if isinstance(vote_sid, str) and _matches_session(session_id, vote_sid):
                    yield {"event": "vote_sync", "data": json.dumps(item)}
    except asyncio.CancelledError:
        pass
    finally:
        broadcaster.unsubscribe(queue)


async def dashboard_generator(
    queue: asyncio.Queue[BroadcastItem | None],
    session_id: str | None = None,
) -> AsyncGenerator[dict]:
    """Teacher stream: per-message events plus dashboard_update snapshots.

    On (re)connect the current persisted state is sent first, so the dashboard
    never stays empty after a restart or refresh that no longer produces new
    messages (the scheduler only broadcasts when it processes new input).
    """
    if session_id:
        try:
            state = await fetch_session_metadata(session_id)
            rank_state_clusters(state)
            yield {"event": "dashboard_update", "data": json.dumps(state)}
        except Exception:
            logger.exception("Failed to emit initial dashboard snapshot for session %s", session_id)
    try:
        while True:
            item: BroadcastItem | None = await queue.get()
            if item is None:
                break
            if isinstance(item, MessageRow):
                if not _matches_session(session_id, item.session_id):
                    continue
                yield _message_event(item)
            else:
                if item.get("session_ended") or item.get("event") == "vote_sync":
                    continue
                session_value = item.get("session_id")
                if not isinstance(session_value, str) or not _matches_session(session_id, session_value):
                    continue
                yield {"event": "dashboard_update", "data": json.dumps(item)}
    except asyncio.CancelledError:
        pass
    finally:
        broadcaster.unsubscribe(queue)