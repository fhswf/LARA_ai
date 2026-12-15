"""Coverage for the SSE broadcaster and both generator variants."""

from __future__ import annotations

import asyncio
import json

import pytest

from backend.models.models import MessageRow
from backend.services import sse


def _message(session: str = "S1", message_id: int = 1) -> MessageRow:
    return MessageRow(
        id=message_id,
        session_id=session,
        text="Hallo",
        type="Kommentar",
        is_spam=False,
        processed=True,
        retry_count=0,
    )


async def test_broadcaster_subscribe_unsubscribe_and_fanout() -> None:
    broadcaster = sse.MessageBroadcaster()
    q1 = broadcaster.subscribe()
    q2 = broadcaster.subscribe()

    assert len(broadcaster._queues) == 2
    await broadcaster.broadcast(_message())
    assert q1.get_nowait().text == "Hallo"
    assert q2.get_nowait().text == "Hallo"

    broadcaster.unsubscribe(q1)
    assert q1 not in broadcaster._queues


async def test_broadcaster_drops_full_subscriber() -> None:
    class _FullQueue:
        async def put(self, item) -> None:
            raise asyncio.QueueFull

    broadcaster = sse.MessageBroadcaster()
    queue = _FullQueue()
    broadcaster._queues.append(queue)

    await broadcaster.broadcast(_message())

    assert queue not in broadcaster._queues


def test_message_event_and_session_matching() -> None:
    event = sse._message_event(_message())
    payload = json.loads(event["data"])

    assert event["event"] == "message"
    assert payload == {
        "id": 1,
        "session_id": "S1",
        "text": "Hallo",
        "type": "Kommentar",
        "is_spam": False,
    }
    assert sse._matches_session(None, "S1") is True
    assert sse._matches_session("S1", "S1") is True
    assert sse._matches_session("S2", "S1") is False


async def test_student_generator_handles_all_item_types() -> None:
    queue: asyncio.Queue = asyncio.Queue()
    await queue.put(_message("S1", 1))
    await queue.put(_message("S2", 2))
    await queue.put({"session_ended": True, "session_id": "S1"})
    await queue.put({"session_ended": True, "session_id": "S2"})
    await queue.put({"event": "vote_sync", "session_id": "S1", "upvotes": {"1": 2}})
    await queue.put({"event": "other", "session_id": "S1"})
    await queue.put(None)

    events = [event async for event in sse.event_generator(queue, session_id="S1")]

    assert [event["event"] for event in events] == [
        "message",
        "session_ended",
        "vote_sync",
    ]


async def test_student_generator_without_session_filter() -> None:
    queue: asyncio.Queue = asyncio.Queue()
    await queue.put(_message("S2", 2))
    await queue.put(None)

    events = [event async for event in sse.event_generator(queue)]

    assert len(events) == 1
    assert json.loads(events[0]["data"])["session_id"] == "S2"


async def test_student_generator_cancellation_unsubscribes() -> None:
    queue: asyncio.Queue = asyncio.Queue()
    sse.broadcaster._queues.append(queue)
    generator = sse.event_generator(queue)

    task = asyncio.create_task(generator.__anext__())
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(StopAsyncIteration):
        await task
    assert queue not in sse.broadcaster._queues


async def test_dashboard_generator_initial_snapshot_error(monkeypatch) -> None:
    async def fail(_session_id: str) -> dict:
        raise RuntimeError("snapshot failed")

    monkeypatch.setattr(sse, "fetch_session_metadata", fail)
    queue: asyncio.Queue = asyncio.Queue()
    await queue.put(None)

    events = [event async for event in sse.dashboard_generator(queue, "S1")]

    assert events == []


async def test_dashboard_generator_filters_and_formats_items(monkeypatch) -> None:
    async def state(session_id: str) -> dict:
        return {
            "session_id": session_id,
            "messages": [],
            "clusters": [],
            "summaries": [],
            "spam": [],
        }

    monkeypatch.setattr(sse, "fetch_session_metadata", state)
    queue: asyncio.Queue = asyncio.Queue()
    await queue.put(_message("S1", 1))
    await queue.put(_message("S2", 2))
    await queue.put({"session_ended": True, "session_id": "S1"})
    await queue.put({"event": "vote_sync", "session_id": "S1"})
    await queue.put({"session_id": "S1", "messages": []})
    await queue.put({"session_id": "S2", "messages": []})
    await queue.put({"session_id": 42})
    await queue.put(None)

    events = [
        event async for event in sse.dashboard_generator(queue, session_id="S1")
    ]

    assert [event["event"] for event in events] == [
        "dashboard_update",
        "message",
        "dashboard_update",
    ]


async def test_dashboard_generator_cancellation_unsubscribes() -> None:
    queue: asyncio.Queue = asyncio.Queue()
    sse.broadcaster._queues.append(queue)
    generator = sse.dashboard_generator(queue)

    task = asyncio.create_task(generator.__anext__())
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(StopAsyncIteration):
        await task
    assert queue not in sse.broadcaster._queues
