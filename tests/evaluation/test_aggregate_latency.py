"""Tests for the multi-run IT50 latency report."""

from __future__ import annotations

from pathlib import Path

from evaluation.golden_run.aggregate_latency import (
    aggregate_runs,
    load_run,
    render_latency_report,
)


def _run(name: str, samples: list[dict]) -> dict:
    return {
        "run": name,
        "meta": {
            "started_at": "2026-12-13T10:00:00+00:00",
            "production": {
                "settings": {
                    "SCHEDULER_POLL_INTERVAL_SECONDS": "0.5",
                    "LLM_MODEL_NAME": "openai/gpt-6-luna",
                    "EMBEDDING_MODEL": "openai/text-embedding-3-large",
                    "CLUSTER_SIMILARITY_THRESHOLD": "0.275",
                }
            },
        },
        "samples": samples,
    }


def test_load_run_reads_meta_and_snapshot(tmp_path: Path) -> None:
    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    (run_dir / "run_meta.json").write_text(
        '{"production": {"settings": {}}}\n', encoding="utf-8"
    )
    (run_dir / "final_state.json").write_text(
        '{"latency_samples": [{"dataset_id": "DB50T_001"}]}\n',
        encoding="utf-8",
    )

    loaded = load_run(run_dir)

    assert loaded["run"] == "run1"
    assert loaded["samples"] == [{"dataset_id": "DB50T_001"}]


def test_aggregate_runs_combines_stages_and_message_rows() -> None:
    runs = [
        _run(
            "run1",
            [
                {
                    "dataset_id": "DB50T_001",
                    "predicted_type": "Frage",
                    "predicted_is_spam": False,
                    "post_response_ms": 10.0,
                    "processing_ms": 100.0,
                    "student_visible_ms": 110.0,
                    "dashboard_visible_ms": 500.0,
                }
            ],
        ),
        _run(
            "run2",
            [
                {
                    "dataset_id": "DB50T_001",
                    "predicted_type": "Frage",
                    "predicted_is_spam": False,
                    "post_response_ms": 20.0,
                    "processing_ms": 300.0,
                    "student_visible_ms": 310.0,
                    "dashboard_visible_ms": 700.0,
                }
            ],
        ),
    ]

    aggregate = aggregate_runs(runs)

    assert aggregate["runs"] == 2
    assert aggregate["samples"] == 2
    assert aggregate["combined"]["stages"]["processing"]["n"] == 2
    assert aggregate["combined"]["stages"]["processing"]["mean_ms"] == 200.0
    assert len(aggregate["per_message"]) == 1
    assert aggregate["per_message"][0]["dataset_id"] == "DB50T_001"
    assert aggregate["per_message"][0]["processing"]["n"] == 2


def test_render_latency_report_contains_tables_and_caveats() -> None:
    aggregate = aggregate_runs(
        [
            _run(
                "run1",
                [
                    {
                        "dataset_id": "DB50T_001",
                        "predicted_type": "Frage",
                        "predicted_is_spam": False,
                        "post_response_ms": 10.0,
                        "processing_ms": 100.0,
                        "student_visible_ms": 110.0,
                        "dashboard_visible_ms": 500.0,
                    }
                ],
            )
        ]
    )

    markdown = render_latency_report(aggregate)

    assert "# IT50-Latenzmessung" in markdown
    assert "## Messaufbau" in markdown
    assert "## Gesamtergebnis" in markdown
    assert "## Pro Lauf" in markdown
    assert "## Pro Nachricht" in markdown
    assert "## Einordnung und Grenzen" in markdown
    assert "DB50T_001" in markdown
    assert "0.5" in markdown
