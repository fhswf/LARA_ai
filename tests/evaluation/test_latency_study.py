"""Tests for latency-study sampling, batching, and aggregation."""

from __future__ import annotations

import asyncio

from evaluation.embedding_model_study.scripts import latency_study as ls


def _messages(count: int = 120) -> list[dict]:
    return [
        {"id": f"M{index:03d}", "text": f"Nachricht {index}"}
        for index in range(count)
    ]


def test_choose_unique_texts_is_deterministic_and_unique() -> None:
    first = ls.choose_unique_texts(_messages(), n_texts=100, seed=42)
    second = ls.choose_unique_texts(_messages(), n_texts=100, seed=42)

    assert [message["id"] for message in first] == [
        message["id"] for message in second
    ]
    assert len({message["id"] for message in first}) == 100


def test_choose_unique_texts_ignores_duplicates_and_empty() -> None:
    messages = _messages(10) + [
        {"id": "D1", "text": "Nachricht 0"},
        {"id": "E1", "text": "   "},
    ]
    chosen = ls.choose_unique_texts(messages, n_texts=8, seed=1)

    assert len(chosen) == 8
    assert len({message["text"] for message in chosen}) == 8


def test_split_batches_uses_production_size() -> None:
    batches = ls.split_batches([str(index) for index in range(100)], 64)

    assert [len(batch) for batch in batches] == [64, 36]


def test_stats_are_serializable_and_include_p95() -> None:
    stats = ls._stats([10.0, 20.0, 30.0])

    assert stats["count"] == 3
    assert stats["mean_ms"] == 20.0
    assert stats["median_ms"] == 20.0
    assert stats["min_ms"] == 10.0
    assert stats["max_ms"] == 30.0
    assert stats["p95_ms"] == 30.0


def test_summarize_groups_models_and_errors() -> None:
    batches = [
        {"model": "A", "latency_ms": 10.0, "status": "ok"},
        {"model": "A", "latency_ms": 20.0, "status": "ok"},
        {"model": "A", "latency_ms": 30.0, "status": "error"},
        {"model": "B", "latency_ms": 40.0, "status": "ok"},
    ]
    runs = [
        {"model": "A", "total_ms": 100.0, "n_texts": 100, "status": "ok"},
        {"model": "B", "total_ms": 200.0, "n_texts": 100, "status": "ok"},
    ]

    summary = ls.summarize(batches, runs, {"A": 1536, "B": 3072})

    assert summary["A"]["batch"]["count"] == 2
    assert summary["A"]["errors"] == 1
    assert summary["A"]["ms_per_text_mean"] == 1.0
    assert summary["B"]["batch"]["mean_ms"] == 40.0


def test_measure_batch_reports_errors_without_retry() -> None:
    class _BrokenEmbeddings:
        async def create(self, **_kwargs):
            raise RuntimeError("proxy down")

    class _Client:
        embeddings = _BrokenEmbeddings()

    result = asyncio.run(ls.measure_batch(_Client(), "model", ["text"]))

    assert result["status"] == "error"
    assert "proxy down" in result["error"]
    assert result["latency_ms"] >= 0.0
