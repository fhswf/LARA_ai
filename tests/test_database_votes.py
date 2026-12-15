"""DB-layer tests for the votes table: schema, counting, cascade on session delete."""

from __future__ import annotations

import uuid

from helpers import create_visible_message

from backend.core import database


def _sid() -> str:
    return "sess-" + uuid.uuid4().hex[:8]


async def test_duplicate_vote_not_counted_twice() -> None:
    session = _sid()
    msg_id = await create_visible_message(session, "Hallo")
    token = "tok-1"

    assert await database.insert_vote(msg_id, token) is True
    assert await database.insert_vote(msg_id, token) is False
    assert await database.get_vote_counts([msg_id]) == {msg_id: 1}


async def test_votes_are_per_message_and_per_client_token() -> None:
    session = _sid()
    msg_id = await create_visible_message(session, "Hallo")

    assert await database.insert_vote(msg_id, "tok-a") is True
    assert await database.insert_vote(msg_id, "tok-b") is True
    assert await database.get_vote_counts([msg_id]) == {msg_id: 2}


async def test_vote_counts_default_to_zero_for_unvoted_ids() -> None:
    session = _sid()
    m1 = await create_visible_message(session, "eins")
    m2 = await create_visible_message(session, "zwei")

    await database.insert_vote(m1, "tok-a")
    assert await database.get_vote_counts([m1, m2]) == {m1: 1, m2: 0}


async def test_session_messages_include_upvote_counts() -> None:
    session = _sid()
    m1 = await create_visible_message(session, "eins")
    m2 = await create_visible_message(session, "zwei")

    await database.insert_vote(m1, "tok-a")
    await database.insert_vote(m1, "tok-b")
    await database.insert_vote(m2, "tok-a")

    rows = await database.get_session_messages(session)
    assert {row["id"]: row["upvotes"] for row in rows} == {m1: 2, m2: 1}


async def test_deleting_session_cascades_to_votes() -> None:
    session = _sid()
    msg_id = await create_visible_message(session, "Hallo")
    await database.insert_vote(msg_id, "tok-a")
    await database.insert_vote(msg_id, "tok-b")

    await database.delete_session(session)

    assert await database.get_vote_counts([msg_id]) == {msg_id: 0}


async def test_all_upvote_counts_grouped_by_session() -> None:
    s1 = _sid()
    s2 = _sid()
    a = await create_visible_message(s1, "a")
    b = await create_visible_message(s1, "b")
    c = await create_visible_message(s2, "c")

    await database.insert_vote(a, "t1")
    await database.insert_vote(a, "t2")
    await database.insert_vote(b, "t1")
    await database.insert_vote(c, "t1")

    counts = await database.get_all_upvote_counts()
    assert counts[s1] == {a: 2, b: 1}
    assert counts[s2] == {c: 1}