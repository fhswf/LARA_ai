"""Tests for the golden-run markdown report."""

from __future__ import annotations

from evaluation.golden_run.evaluate import evaluate_run
from evaluation.golden_run.report import render_markdown_report


def _dataset() -> dict:
    return {
        "session_id": "mini_dev",
        "topics": [
            {
                "id": 1,
                "label": "Zellatmung",
                "type": "Frage",
                "key_points": ["ATP", "Mitochondrium"],
            },
            {
                "id": 2,
                "label": "Labor",
                "type": "Kommentar",
                "key_points": ["Sicherheit", "Vorbereitung"],
            },
        ],
        "messages": [
            {
                "id": "L1",
                "text": "Wo entsteht ATP?",
                "topic_id": 1,
                "type": "Frage",
                "is_spam": False,
                "spam_type": None,
            },
            {
                "id": "L2",
                "text": "Was macht das Mitochondrium?",
                "topic_id": 1,
                "type": "Frage",
                "is_spam": False,
                "spam_type": None,
            },
            {
                "id": "L3",
                "text": "Sicherheit ist wichtig.",
                "topic_id": 2,
                "type": "Kommentar",
                "is_spam": False,
                "spam_type": None,
            },
            {
                "id": "L4",
                "text": "Bitte früher vorbereiten.",
                "topic_id": 2,
                "type": "Kommentar",
                "is_spam": False,
                "spam_type": None,
            },
            {
                "id": "S1",
                "text": "Kauft billige Handschuhe!",
                "topic_id": None,
                "type": "Kommentar",
                "is_spam": True,
                "spam_type": "Werbung",
            },
        ],
    }


def _snapshot() -> dict:
    return {
        "session_id": "ABC123",
        "all_messages": [
            {
                "db_id": 101,
                "dataset_id": "L1",
                "text": "Wo entsteht ATP?",
                "type": "Frage",
                "is_spam": False,
                "processed": True,
                "cluster_id": 1,
            },
            {
                "db_id": 102,
                "dataset_id": "L2",
                "text": "Was macht das Mitochondrium?",
                "type": "Frage",
                "is_spam": False,
                "processed": True,
                "cluster_id": 1,
            },
            {
                "db_id": 103,
                "dataset_id": "L3",
                "text": "Sicherheit ist wichtig.",
                "type": "Kommentar",
                "is_spam": False,
                "processed": True,
                "cluster_id": 2,
            },
            {
                "db_id": 104,
                "dataset_id": "L4",
                "text": "Bitte früher vorbereiten.",
                "type": "Kommentar",
                "is_spam": False,
                "processed": True,
                "cluster_id": 2,
            },
            {
                "db_id": 105,
                "dataset_id": "S1",
                "text": "Kauft billige Handschuhe!",
                "type": "Kommentar",
                "is_spam": True,
                "processed": True,
                "cluster_id": None,
            },
        ],
        "clusters": [
            {
                "id": 1,
                "type": "Frage",
                "message_count": 2,
                "summary": "ATP und Mitochondrium sind zentral.",
            },
            {
                "id": 2,
                "type": "Kommentar",
                "message_count": 2,
                "summary": "Sicherheit und Vorbereitung im Labor.",
            },
        ],
        "dashboard_message_ids": [101, 102, 103, 104],
        "votes": [{"message_id": 101, "client_token": "a"}],
        "dashboard_events": 3,
        "batch_durations_seconds": [10.0],
        "errors": [],
    }


def _meta() -> dict:
    return {
        "started_at": "2026-10-25T10:00:00+00:00",
        "finished_at": "2026-10-25T10:00:12+00:00",
        "duration_seconds": 12.3,
        "dataset_path": "evaluation/golden_run/data/dev/bio20_dev.json",
        "dataset_sha256": "abc123",
        "app": {
            "base_url": "http://127.0.0.1:8001",
            "session_id": "ABC123",
            "database_path": "results/dev/runtime/golden.db",
            "server_log": "results/dev/runtime/server.log",
        },
        "git": {"commit": "deadbeef", "branch": "feature", "dirty": False},
        "production": {
            "settings": {
                "LLM_MODEL_NAME": "openai/gpt-6-luna",
                "EMBEDDING_MODEL": "openai/text-embedding-3-large",
                "CLUSTER_SIMILARITY_THRESHOLD": "0.345",
                "SCHEDULER_POLL_INTERVAL_SECONDS": "3",
            },
            "classification_prompt_version": "V3",
            "summary_prompt_version": "V2",
            "llm_gateway_sha256": "feedface",
        },
        "runner": {"batch_size": 5, "votes": True},
        "status": "pass",
    }


def test_perfect_report_contains_core_evidence() -> None:
    report = evaluate_run(_dataset(), _snapshot())

    markdown = render_markdown_report(report, _meta())

    assert "# Golden Run" in markdown
    assert "mini_dev" in markdown
    assert "Status: **pass**" in markdown
    assert "openai/gpt-6-luna" in markdown
    assert "0.345" in markdown
    assert "ARI" in markdown
    assert "1.00" in markdown
    assert "ATP" in markdown
    assert "Keine Auffälligkeiten." in markdown


def test_report_lists_failure_issues() -> None:
    snapshot = _snapshot()
    del snapshot["clusters"][0]["summary"]
    report = evaluate_run(_dataset(), snapshot)

    markdown = render_markdown_report(report, _meta())

    assert "Status: **fail**" in markdown
    assert "without summary" in markdown


def test_report_handles_missing_metadata_sections() -> None:
    report = evaluate_run(_dataset(), _snapshot())

    markdown = render_markdown_report(report, {})

    assert "# Golden Run" in markdown
    assert "Status: **pass**" in markdown


def test_report_renders_per_message_latency_section() -> None:
    snapshot = _snapshot()
    snapshot["latency_samples"] = [
        {
            "db_id": 101,
            "dataset_id": "L1",
            "post_response_ms": 10.0,
            "processing_ms": 2000.0,
            "student_visible_ms": 2100.0,
            "dashboard_visible_ms": 5000.0,
        },
        {
            "db_id": 102,
            "dataset_id": "L2",
            "post_response_ms": 20.0,
            "processing_ms": 3000.0,
            "student_visible_ms": None,
            "dashboard_visible_ms": None,
        },
    ]

    report = evaluate_run(_dataset(), snapshot)
    markdown = render_markdown_report(report, _meta())

    assert report["latency"]["samples"] == 2
    assert report["latency"]["stages"]["processing"]["n"] == 2
    assert report["latency"]["stages"]["student_visible"]["n"] == 1
    assert "## Latenz pro Nachricht" in markdown
    assert "POST → verarbeitet" in markdown
    assert "POST → Student sichtbar" in markdown
    assert "2500.0" in markdown


def test_report_omits_latency_section_when_not_measured() -> None:
    report = evaluate_run(_dataset(), _snapshot())
    markdown = render_markdown_report(report, _meta())

    assert report["latency"]["samples"] == 0
    assert "## Latenz pro Nachricht" not in markdown


def test_report_renders_cluster_diagnostics() -> None:
    snapshot = _snapshot()
    snapshot["all_messages"][1]["cluster_id"] = 2
    snapshot["all_messages"][3]["cluster_id"] = 3
    snapshot["all_messages"][2]["cluster_id"] = 1
    snapshot["clusters"] = [
        {"id": 1, "type": "Frage", "message_count": 2, "summary": "Gemischt."},
        {"id": 2, "type": "Frage", "message_count": 1, "summary": "ATP."},
        {"id": 3, "type": "Kommentar", "message_count": 1, "summary": "Vorbereitung."},
    ]

    report = evaluate_run(_dataset(), snapshot)
    markdown = render_markdown_report(report, _meta())

    assert "## Similarity-Gate" not in markdown
    assert "## Clustering-Diagnose" in markdown
    assert "Split-Topics" in markdown
    assert "Gemischte Cluster" in markdown
    assert "L1/L3" in markdown
    assert "## Key-Point-Evidenz" in markdown
    assert "mitochondrium" in markdown
