"""Offline coverage for the batch scheduler and its side-effect boundaries."""

from __future__ import annotations

import asyncio
from typing import ClassVar

import numpy as np

from backend.models.models import MessageRow
from backend.services import batch_scheduler as bs


def _msg(retry_count: int = 0) -> MessageRow:
    return MessageRow(
        id=1,
        session_id="S1",
        text="Hallo",
        type=None,
        is_spam=False,
        processed=False,
        retry_count=retry_count,
    )


def _row() -> dict:
    return {
        "id": 1,
        "session_id": "S1",
        "text": "Hallo",
        "type": None,
        "is_spam": False,
        "processed": False,
        "retry_count": 0,
    }


def test_majority_type_covers_all_branches() -> None:
    assert bs._majority_type([]) == "Kommentar"
    assert bs._majority_type([None, "Unklassifiziert"]) == "Kommentar"
    assert bs._majority_type(["Frage", "Frage", "Kommentar"]) == "Frage"
    assert bs._majority_type(["Frage", "Kommentar"]) == "Kommentar"


def test_summary_cache_lru_evicts_oldest() -> None:
    scheduler = bs.BatchScheduler()
    scheduler.summary_cache_cap = 2

    scheduler._cache_summary(frozenset({"a"}), "A")
    scheduler._cache_summary(frozenset({"b"}), "B")
    scheduler._cache_summary(frozenset({"a"}), "A2")
    scheduler._cache_summary(frozenset({"c"}), "C")

    assert list(scheduler._summary_cache) == [frozenset({"a"}), frozenset({"c"})]
    assert scheduler._summary_cache[frozenset({"a"})] == "A2"


async def test_broadcast_vote_sync_only_emits_changes(monkeypatch) -> None:
    broadcasts: list[dict] = []
    counts = {"S1": {1: 2}}

    async def fake_counts():
        return counts

    async def fake_broadcast(item):
        broadcasts.append(item)

    monkeypatch.setattr(bs, "get_all_upvote_counts", fake_counts)
    monkeypatch.setattr(bs.broadcaster, "broadcast", fake_broadcast)

    scheduler = bs.BatchScheduler()
    await scheduler._broadcast_vote_sync()
    await scheduler._broadcast_vote_sync()
    counts = {"S1": {1: 3}}
    await scheduler._broadcast_vote_sync()

    assert [item["upvotes"] for item in broadcasts] == [{1: 2}, {1: 3}]


async def test_rebuild_store_handles_error_empty_and_samples(monkeypatch) -> None:
    scheduler = bs.BatchScheduler()
    rebuilt: list[tuple[str, list[tuple[str, str]]]] = []

    async def failing_samples():
        raise RuntimeError("db unavailable")

    monkeypatch.setattr(bs, "get_classified_samples", failing_samples)
    await scheduler._rebuild_embedding_store()

    async def empty_samples():
        return []

    monkeypatch.setattr(bs, "get_classified_samples", empty_samples)
    await scheduler._rebuild_embedding_store()

    async def samples():
        return [("1", "alpha", "S1"), ("2", "beta", "S1")]

    class _Store:
        async def rebuild_from_texts(self, pairs, embed_batch):
            rebuilt.append(("S1", pairs))

    monkeypatch.setattr(bs, "get_classified_samples", samples)
    monkeypatch.setattr(bs, "get_store", lambda *_: _Store())
    monkeypatch.setattr(bs.vector_service, "embedding_dimension", lambda: 4)

    await scheduler._rebuild_embedding_store()

    assert rebuilt == [("S1", [("1", "alpha"), ("2", "beta")])]


async def test_run_processes_rows_and_stops(monkeypatch) -> None:
    scheduler = bs.BatchScheduler()
    calls: list[object] = []
    stop = asyncio.Event()

    async def rows():
        return [_row()]

    async def process(msg):
        calls.append(("process", msg.id))

    async def clustering(sessions):
        calls.append(("cluster", sessions))

    async def votes():
        calls.append(("votes", None))

    async def rebuild():
        calls.append(("rebuild", None))

    async def sleep(_seconds):
        calls.append(("sleep", None))
        stop.set()

    monkeypatch.setattr(bs, "get_unprocessed_messages", rows)
    monkeypatch.setattr(scheduler, "_process_message", process)
    monkeypatch.setattr(scheduler, "_run_clustering_step", clustering)
    monkeypatch.setattr(scheduler, "_broadcast_vote_sync", votes)
    monkeypatch.setattr(scheduler, "_rebuild_embedding_store", rebuild)
    monkeypatch.setattr(bs.asyncio, "sleep", sleep)

    await scheduler.run(stop)

    assert calls == [
        ("rebuild", None),
        ("process", 1),
        ("cluster", {"S1"}),
        ("votes", None),
        ("sleep", None),
    ]


async def test_run_handles_empty_batch_and_loop_errors(monkeypatch) -> None:
    scheduler = bs.BatchScheduler()
    stop = asyncio.Event()
    calls: list[str] = []
    attempts = 0

    async def flaky_rows():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary")
        return []

    async def votes():
        calls.append("votes")

    async def rebuild():
        calls.append("rebuild")

    async def sleep(_seconds):
        if attempts >= 2:
            stop.set()

    monkeypatch.setattr(bs, "get_unprocessed_messages", flaky_rows)
    monkeypatch.setattr(scheduler, "_broadcast_vote_sync", votes)
    monkeypatch.setattr(scheduler, "_rebuild_embedding_store", rebuild)
    monkeypatch.setattr(bs.asyncio, "sleep", sleep)

    await scheduler.run(stop)

    assert calls == ["rebuild", "votes"]


async def test_process_message_embedding_failure(monkeypatch) -> None:
    scheduler = bs.BatchScheduler()
    updated: list[MessageRow] = []

    async def fail(_text):
        raise RuntimeError("embedding down")

    async def update(msg):
        updated.append(msg)

    monkeypatch.setattr(bs.vector_service, "get_embedding", fail)
    monkeypatch.setattr(bs, "update_message", update)

    await scheduler._process_message(_msg())

    assert updated == []


async def test_process_message_success_spam_and_unclassified(monkeypatch) -> None:
    scheduler = bs.BatchScheduler()
    updated: list[MessageRow] = []
    broadcast: list[MessageRow] = []
    added: list[tuple[str, np.ndarray]] = []
    responses = iter(
        [
            {"is_spam": False, "message_type": "Kommentar"},
            {"is_spam": True, "message_type": "Kommentar"},
            {"is_spam": False, "message_type": "Unklassifiziert"},
        ]
    )

    class _Store:
        def add(self, message_id, vector):
            added.append((message_id, vector))

    async def embed(_text):
        return np.ones(4, dtype=np.float32)

    async def classify(*_args, **_kwargs):
        return next(responses)

    async def update(msg):
        updated.append(msg)

    async def send(msg):
        broadcast.append(msg)

    monkeypatch.setattr(bs.vector_service, "get_embedding", embed)
    monkeypatch.setattr(bs, "get_store", lambda *_: _Store())
    monkeypatch.setattr(bs.llm_client, "classify_message", classify)
    monkeypatch.setattr(bs, "update_message", update)
    monkeypatch.setattr(bs.broadcaster, "broadcast", send)

    for message in (_msg(), _msg(), _msg()):
        await scheduler._process_message(message)

    assert len(updated) == 3
    assert len(added) == 1
    assert len(broadcast) == 2


async def test_process_message_retry_and_exhaustion(monkeypatch) -> None:
    scheduler = bs.BatchScheduler()
    scheduler.max_retry_count = 2
    updated: list[MessageRow] = []

    async def embed(_text):
        return np.ones(4, dtype=np.float32)

    async def fail(*_args, **_kwargs):
        raise RuntimeError("llm down")

    async def update(msg):
        updated.append(msg)

    monkeypatch.setattr(bs.vector_service, "get_embedding", embed)
    monkeypatch.setattr(bs, "get_store", lambda *_: object())
    monkeypatch.setattr(bs.llm_client, "classify_message", fail)
    monkeypatch.setattr(bs, "update_message", update)

    retry = _msg(retry_count=0)
    await scheduler._process_message(retry)
    assert retry.retry_count == 1
    assert retry.processed is False

    exhausted = _msg(retry_count=1)
    await scheduler._process_message(exhausted)
    assert exhausted.retry_count == 2
    assert exhausted.processed is True
    assert exhausted.type == "Unklassifiziert"


async def test_clustering_step_skips_missing_and_empty_stores(monkeypatch) -> None:
    scheduler = bs.BatchScheduler()
    bs.registry._stores = {"empty": type("Store", (), {"ids": []})()}

    await scheduler._run_clustering_step({"missing", "empty"})


async def test_clustering_step_persists_and_broadcasts(monkeypatch) -> None:
    scheduler = bs.BatchScheduler()
    events: list[object] = []

    class _Store:
        ids: ClassVar[list[str]] = ["1", "2"]

        def similarity_matrix(self):
            return np.eye(2)

    async def text_map(ids):
        return {"1": ("a", "S1", "Frage"), "2": ("b", "S1", "Frage")}

    async def reset(_sid):
        events.append("reset")

    async def persist(clusters, mapping):
        events.append(("persist", clusters))

    async def metadata(_sid):
        return {"session_id": "S1", "messages": [], "clusters": []}

    async def send(state):
        events.append(("broadcast", state["session_id"]))

    bs.registry._stores = {"S1": _Store()}
    monkeypatch.setattr(bs, "get_messages_text_by_ids", text_map)
    monkeypatch.setattr(bs, "cluster_by_type", lambda *_: [["1"], ["2"]])
    monkeypatch.setattr(bs, "reset_session_clusters", reset)
    monkeypatch.setattr(scheduler, "_persist_clusters", persist)
    monkeypatch.setattr(bs, "fetch_session_metadata", metadata)
    monkeypatch.setattr(bs, "rank_state_clusters", lambda _state: None)
    monkeypatch.setattr(bs.broadcaster, "broadcast", send)

    await scheduler._run_clustering_step({"S1"})

    assert events == [
        "reset",
        ("persist", [["1"], ["2"]]),
        ("broadcast", "S1"),
    ]


async def test_clustering_step_handles_session_errors(monkeypatch) -> None:
    scheduler = bs.BatchScheduler()

    class _Store:
        ids: ClassVar[list[str]] = ["1"]

        def similarity_matrix(self):
            return np.eye(1)

    async def fail(_ids):
        raise RuntimeError("db down")

    bs.registry._stores = {"S1": _Store()}
    monkeypatch.setattr(bs, "get_messages_text_by_ids", fail)

    await scheduler._run_clustering_step({"S1"})


async def test_persist_clusters_uses_cache_and_persists(monkeypatch) -> None:
    scheduler = bs.BatchScheduler()
    calls: list[object] = []
    summaries: list[tuple[str, ...]] = []

    async def summarize(texts, **_kwargs):
        summaries.append(tuple(sorted(texts)))
        return "Summary"

    async def insert_cluster(session_id, count, cluster_type):
        calls.append(("cluster", session_id, count, cluster_type))
        return 7

    async def insert_summary(cluster_id, session_id, text):
        calls.append(("summary", cluster_id, session_id, text))
        return 1

    async def assign(ids, cluster_id):
        calls.append(("assign", ids, cluster_id))

    monkeypatch.setattr(bs.llm_client, "summarize_cluster", summarize)
    monkeypatch.setattr(bs, "insert_cluster", insert_cluster)
    monkeypatch.setattr(bs, "insert_summary", insert_summary)
    monkeypatch.setattr(bs, "assign_cluster", assign)

    text_map = {
        "1": ("a", "S1", "Frage"),
        "2": ("b", "S1", "Kommentar"),
    }
    await scheduler._persist_clusters([["1", "2"]], text_map)

    assert summaries == [("a", "b")]
    assert calls == [
        ("cluster", "S1", 2, "Kommentar"),
        ("summary", 7, "S1", "Summary"),
        ("assign", [1, 2], 7),
    ]

    await scheduler._persist_clusters([["1", "2"]], text_map)
    assert summaries == [("a", "b")]


async def test_persist_clusters_fallback_and_timeout(monkeypatch) -> None:
    scheduler = bs.BatchScheduler()
    inserts: list[tuple] = []

    async def bad_summary(*_args, **_kwargs):
        return 42

    async def insert_cluster(session_id, count, cluster_type):
        inserts.append((session_id, count, cluster_type))
        return 8

    async def insert_summary(cluster_id, session_id, text):
        inserts.append((cluster_id, session_id, text))
        return 1

    async def assign(_ids, _cluster_id):
        return None

    monkeypatch.setattr(bs.llm_client, "summarize_cluster", bad_summary)
    monkeypatch.setattr(bs, "insert_cluster", insert_cluster)
    monkeypatch.setattr(bs, "insert_summary", insert_summary)
    monkeypatch.setattr(bs, "assign_cluster", assign)

    await scheduler._persist_clusters(
        [["1"]], {"1": ("a", "S1", "Kommentar")}
    )
    assert ("S1", 1, "Kommentar") in inserts
    assert ("summary", 8, "S1", "Zusammenfassung nicht verfügbar") not in inserts
    assert (8, "S1", "Zusammenfassung nicht verfügbar") in inserts

    async def slow_summary(*_args, **_kwargs):
        await asyncio.sleep(1)

    scheduler.cluster_summary_timeout_seconds = 0.001
    monkeypatch.setattr(bs.llm_client, "summarize_cluster", slow_summary)
    scheduler._summary_cache.clear()
    await scheduler._persist_clusters(
        [["2"]], {"2": ("b", "S1", "Kommentar")}
    )
    assert (8, "S1", "Zusammenfassung nicht verfügbar") in inserts
