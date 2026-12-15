"""Aggregate per-message latency samples for golden runs."""

from __future__ import annotations

import math
from typing import Any


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(p / 100 * len(ordered))
    return ordered[min(max(rank - 1, 0), len(ordered) - 1)]


def latency_stats(values: list[float]) -> dict[str, Any]:
    """Return count and descriptive statistics for latency values in ms."""
    clean = [float(value) for value in values if value is not None]
    return {
        "n": len(clean),
        "mean_ms": sum(clean) / len(clean) if clean else None,
        "p50_ms": _percentile(clean, 50),
        "p95_ms": _percentile(clean, 95),
        "min_ms": min(clean) if clean else None,
        "max_ms": max(clean) if clean else None,
    }


def summarize_message_latencies(samples: list[dict]) -> dict[str, Any]:
    """Summarize the three end-to-end stages plus the HTTP response time."""
    fields = {
        "post_response": "post_response_ms",
        "processing": "processing_ms",
        "student_visible": "student_visible_ms",
        "dashboard_visible": "dashboard_visible_ms",
    }
    return {
        "samples": len(samples),
        "stages": {
            stage: latency_stats(
                [
                    sample[field]
                    for sample in samples
                    if sample.get(field) is not None
                ]
            )
            for stage, field in fields.items()
        },
    }


def effective_processing_ns(
    processed_ns: int | None, student_ns: int | None
) -> int | None:
    """Use the earliest observable completion of the processing stage."""
    candidates = [value for value in (processed_ns, student_ns) if value is not None]
    return min(candidates) if candidates else None


def _event_ns(event: dict) -> int | None:
    value = event.get("received_monotonic_ns")
    return int(value) if isinstance(value, int) else None


def first_message_event_ns(events: list[dict], message_id: int) -> int | None:
    """Return the first monotonic receive time for a matching SSE message."""
    matches = [
        timestamp
        for event in events
        if event.get("event") == "message"
        and isinstance(event.get("data"), dict)
        and event["data"].get("id") == message_id
        and (timestamp := _event_ns(event)) is not None
    ]
    return min(matches) if matches else None


def first_dashboard_snapshot_ns(events: list[dict], message_id: int) -> int | None:
    """Return the first dashboard snapshot receive time containing a message."""
    matches: list[int] = []
    for event in events:
        if event.get("event") != "dashboard_update":
            continue
        data = event.get("data")
        if not isinstance(data, dict):
            continue
        present = {
            int(message["id"])
            for message in data.get("messages", [])
            if isinstance(message, dict) and "id" in message
        }
        timestamp = _event_ns(event)
        if message_id in present and timestamp is not None:
            matches.append(timestamp)
    return min(matches) if matches else None
