"""SSE generator tests for the vote_sync event and dashboard snapshots."""

from __future__ import annotations

import asyncio
import json
import uuid

from helpers import create_visible_message

from backend.services.sse import dashboard_generator, event_generator


def _vote_sync(session_id: str, counts: dict) -> dict:
    return {"event": "vote_sync", "session_id": session_id, "upvotes": counts}


def _dashboard_update(session_id: str) -> dict:
    return {
        "session_id": session_id,
        "messages": [],
        "clusters": [],
        "summaries": [],
        "spam": [],
    }


async def _drain(generator_factory, session_id: str, items: list[object]) -> list[dict]:
    queue: asyncio.Queue[object] = asyncio.Queue()
    for item in items:
        await queue.put(item)
    await queue.put(None)

    generator = generator_factory(queue, session_id=session_id)
    collected: list[dict] = []
    async for event in generator:
        collected.append(event)
    return collected


async def test_student_stream_yields_vote_sync_for_its_session() -> None:
    events = await _drain(
        event_generator,
        "S1",
        [_vote_sync("S1", {5: 2}), _vote_sync("S2", {9: 1})],
    )

    assert len(events) == 1
    assert events[0]["event"] == "vote_sync"
    payload = json.loads(events[0]["data"])
    assert payload["session_id"] == "S1"
    assert payload["upvotes"] == {"5": 2}


async def test_dashboard_stream_skips_vote_sync_events() -> None:
    events = await _drain(
        dashboard_generator,
        "S1",
        [_vote_sync("S1", {5: 2}), _dashboard_update("S1")],
    )

    assert events[0]["event"] == "dashboard_update"
    assert events[1]["event"] == "dashboard_update"
    assert json.loads(events[1]["data"])["session_id"] == "S1"


async def test_dashboard_generator_emits_initial_snapshot_from_db() -> None:
    session = "snap-" + uuid.uuid4().hex[:8]
    msg_id = await create_visible_message(session, "alte Nachricht von vor dem Neustart")

    queue: asyncio.Queue[object] = asyncio.Queue()
    await queue.put(None)

    collected: list[dict] = []
    async for event in dashboard_generator(queue, session_id=session):
        collected.append(event)

    assert [event["event"] for event in collected] == ["dashboard_update"]
    payload = json.loads(collected[0]["data"])
    assert payload["session_id"] == session
    assert [m["id"] for m in payload["messages"]] == [msg_id]