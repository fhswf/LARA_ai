"""Tests for per-message golden-run latency aggregation."""

from __future__ import annotations

import pytest

from evaluation.golden_run.latency import (
    effective_processing_ns,
    first_dashboard_snapshot_ns,
    first_message_event_ns,
    latency_stats,
    summarize_message_latencies,
)


def test_latency_stats_reports_nearest_rank_percentiles() -> None:
    stats = latency_stats([100.0, 200.0, 300.0, 400.0, 500.0])

    assert stats["n"] == 5
    assert stats["mean_ms"] == pytest.approx(300.0)
    assert stats["p50_ms"] == 300.0
    assert stats["p95_ms"] == 500.0
    assert stats["min_ms"] == 100.0
    assert stats["max_ms"] == 500.0


def test_latency_stats_handles_empty_values() -> None:
    stats = latency_stats([])

    assert stats == {
        "n": 0,
        "mean_ms": None,
        "p50_ms": None,
        "p95_ms": None,
        "min_ms": None,
        "max_ms": None,
    }


def test_summarize_message_latencies_separates_stages_and_missing_values() -> None:
    summary = summarize_message_latencies(
        [
            {
                "post_response_ms": 10.0,
                "processing_ms": 100.0,
                "student_visible_ms": 110.0,
                "dashboard_visible_ms": 200.0,
            },
            {
                "post_response_ms": 20.0,
                "processing_ms": 300.0,
                "student_visible_ms": None,
                "dashboard_visible_ms": None,
            },
        ]
    )

    assert summary["samples"] == 2
    assert summary["stages"]["post_response"]["n"] == 2
    assert summary["stages"]["processing"]["n"] == 2
    assert summary["stages"]["student_visible"] == {
        "n": 1,
        "mean_ms": 110.0,
        "p50_ms": 110.0,
        "p95_ms": 110.0,
        "min_ms": 110.0,
        "max_ms": 110.0,
    }
    assert summary["stages"]["dashboard_visible"]["n"] == 1


def test_effective_processing_uses_earliest_observed_completion() -> None:
    assert effective_processing_ns(2_000, 1_900) == 1_900
    assert effective_processing_ns(1_900, 2_000) == 1_900
    assert effective_processing_ns(None, 1_900) == 1_900
    assert effective_processing_ns(2_000, None) == 2_000
    assert effective_processing_ns(None, None) is None


def test_first_message_event_returns_earliest_matching_id() -> None:
    events = [
        {
            "event": "message",
            "data": {"id": 7},
            "received_monotonic_ns": 300,
        },
        {
            "event": "message",
            "data": {"id": 8},
            "received_monotonic_ns": 100,
        },
        {
            "event": "message",
            "data": {"id": 7},
            "received_monotonic_ns": 200,
        },
    ]

    assert first_message_event_ns(events, 7) == 200
    assert first_message_event_ns(events, 9) is None


def test_first_dashboard_snapshot_returns_earliest_snapshot_with_id() -> None:
    events = [
        {
            "event": "dashboard_update",
            "data": {"messages": [{"id": 1}]},
            "received_monotonic_ns": 300,
        },
        {
            "event": "dashboard_update",
            "data": {"messages": [{"id": 1}, {"id": 7}]},
            "received_monotonic_ns": 500,
        },
        {
            "event": "dashboard_update",
            "data": {"messages": [{"id": 7}]},
            "received_monotonic_ns": 400,
        },
    ]

    assert first_dashboard_snapshot_ns(events, 7) == 400
    assert first_dashboard_snapshot_ns(events, 9) is None
