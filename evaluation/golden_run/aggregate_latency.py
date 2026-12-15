"""Aggregate five IT50 golden runs into a thesis-ready latency report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluation.golden_run.latency import (
    latency_stats,
    summarize_message_latencies,
)

STAGES = (
    ("POST → HTTP 201", "post_response"),
    ("POST → verarbeitet", "processing"),
    ("POST → Student sichtbar", "student_visible"),
    ("POST → Dashboard-Cluster sichtbar", "dashboard_visible"),
)
PLOT_FIELDS = {
    "processing": "processing_ms",
    "student_visible": "student_visible_ms",
    "dashboard_visible": "dashboard_visible_ms",
}


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def load_run(run_dir: str | Path) -> dict:
    """Load metadata and per-message samples from one golden-run directory."""
    path = Path(run_dir)
    meta = json.loads((path / "run_meta.json").read_text(encoding="utf-8"))
    snapshot = json.loads(
        (path / "final_state.json").read_text(encoding="utf-8")
    )
    return {
        "run": path.name,
        "meta": meta,
        "samples": list(snapshot.get("latency_samples", [])),
    }


def aggregate_runs(runs: list[dict]) -> dict:
    """Combine run summaries and per-message latency samples."""
    all_samples = [
        sample
        for run in runs
        for sample in run.get("samples", [])
    ]
    per_message: dict[str, dict] = {}
    for sample in all_samples:
        dataset_id = str(sample.get("dataset_id"))
        entry = per_message.setdefault(
            dataset_id,
            {
                "dataset_id": dataset_id,
                "predicted_type": sample.get("predicted_type"),
                "predicted_is_spam": bool(sample.get("predicted_is_spam")),
                "samples": [],
            },
        )
        entry["samples"].append(sample)

    message_rows = []
    for entry in sorted(per_message.values(), key=lambda item: item["dataset_id"]):
        samples = entry["samples"]
        message_rows.append(
            {
                "dataset_id": entry["dataset_id"],
                "predicted_type": entry["predicted_type"],
                "predicted_is_spam": entry["predicted_is_spam"],
                "visible_count": sum(bool(sample.get("visible")) for sample in samples),
                "n": len(samples),
                **{
                    stage: latency_stats(
                        [
                            sample[field]
                            for sample in samples
                            if sample.get(field) is not None
                        ]
                    )
                    for stage, field in PLOT_FIELDS.items()
                },
            }
        )

    run_rows = [
        {
            "run": run["run"],
            "samples": len(run.get("samples", [])),
            "visible_samples": sum(
                bool(sample.get("visible")) for sample in run.get("samples", [])
            ),
            "latency": summarize_message_latencies(run.get("samples", [])),
        }
        for run in runs
    ]

    return {
        "runs": len(runs),
        "samples": len(all_samples),
        "run_rows": run_rows,
        "combined": summarize_message_latencies(all_samples),
        "per_message": message_rows,
        "meta": runs[0].get("meta", {}) if runs else {},
    }


def _stage_table(rows: list[tuple[str, dict]]) -> list[str]:
    lines = [
        "| Stufe | n | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, stats in rows:
        lines.append(
            f"| {label} | {stats.get('n', 0)} | "
            f"{_fmt(stats.get('mean_ms'))} | "
            f"{_fmt(stats.get('p50_ms'))} | "
            f"{_fmt(stats.get('p95_ms'))} | "
            f"{_fmt(stats.get('max_ms'))} |"
        )
    return lines


def render_latency_report(aggregate: dict) -> str:
    """Render the combined latency report as Markdown."""
    meta = aggregate.get("meta", {})
    settings = meta.get("production", {}).get("settings", {}) or {}
    lines: list[str] = [
        "# IT50-Latenzmessung: End-to-End pro Nachricht",
        "",
        "Stand: 2026-12-13",
        "",
        "## Messaufbau",
        "",
        "| Feld | Wert |",
        "|---|---|",
        f"| Läufe | {aggregate.get('runs', 0)} |",
        f"| Nachrichten-Samples | {aggregate.get('samples', 0)} |",
        f"| Scheduler-Poll (s) | {_fmt(settings.get('SCHEDULER_POLL_INTERVAL_SECONDS'))} |",
        f"| LLM-Modell | {_fmt(settings.get('LLM_MODEL_NAME'))} |",
        f"| Embedding-Modell | {_fmt(settings.get('EMBEDDING_MODEL'))} |",
        f"| Clustering-Threshold | {_fmt(settings.get('CLUSTER_SIMILARITY_THRESHOLD'))} |",
        "| Datensatz | `evaluation/golden_run/data/dev/it50_real.json` |",
        "",
        "Zeitpunkte:",
        "",
        "- **POST → HTTP 201:** Antwortzeit der Ingestion-API.",
        "- **POST → verarbeitet:** erste Beobachtung von `processed=1` in der temporären SQLite-DB.",
        "- **POST → Student sichtbar:** Empfang des passenden `message`-Events im Studenten-SSE-Stream.",
        "- **POST → Dashboard-Cluster sichtbar:** erster `dashboard_update`-Snapshot mit der Nachrichten-ID, also nach Clustering und Summarization.",
        "",
        "## Gesamtergebnis",
        "",
    ]
    lines.extend(
        _stage_table(
            [
                (label, aggregate.get("combined", {}).get("stages", {}).get(key, {}))
                for label, key in STAGES
            ]
        )
    )
    lines.extend(
        [
            "",
            "## Pro Lauf",
            "",
            "| Lauf | n | sichtbar | Verarbeitung Ø | Verarbeitung p95 | Student Ø | Dashboard Ø |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in aggregate.get("run_rows", []):
        stages = row.get("latency", {}).get("stages", {})
        lines.append(
            f"| {row.get('run')} | {row.get('samples', 0)} | "
            f"{row.get('visible_samples', 0)} | "
            f"{_fmt(stages.get('processing', {}).get('mean_ms'))} | "
            f"{_fmt(stages.get('processing', {}).get('p95_ms'))} | "
            f"{_fmt(stages.get('student_visible', {}).get('mean_ms'))} | "
            f"{_fmt(stages.get('dashboard_visible', {}).get('mean_ms'))} |"
        )
    lines.extend(
        [
            "",
            "## Pro Nachricht",
            "",
            "| Nachricht | Typ | Spam | sichtbar | n | Verarbeitung Ø | Verarbeitung p95 | Student Ø | Dashboard Ø |",
            "|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in aggregate.get("per_message", []):
        lines.append(
            f"| {row['dataset_id']} | {_fmt(row.get('predicted_type'))} | "
            f"{'ja' if row.get('predicted_is_spam') else 'nein'} | "
            f"{row.get('visible_count', 0)}/{row.get('n', 0)} | "
            f"{row.get('n', 0)} | "
            f"{_fmt(row.get('processing', {}).get('mean_ms'))} | "
            f"{_fmt(row.get('processing', {}).get('p95_ms'))} | "
            f"{_fmt(row.get('student_visible', {}).get('mean_ms'))} | "
            f"{_fmt(row.get('dashboard_visible', {}).get('mean_ms'))} |"
        )
    lines.extend(
        [
            "",
            "## Einordnung und Grenzen",
            "",
            "- Die Verarbeitungslatenz enthält Wartezeit bis zum nächsten Scheduler-Poll, Embedding und Klassifikation.",
            "- Die Student-Latenz ist die erste sichtbare Chat-Nachricht; sie liegt typischerweise sehr nah an der Verarbeitungslatenz.",
            "- Die Dashboard-Latenz enthält zusätzlich Clustering und Summary-Erzeugung und wird daher stark von der Batch-Grenze bestimmt.",
            "- Nachrichten im selben Batch teilen sich den Dashboard-Zeitpunkt; die Latenz hängt damit auch von der Batch-Position ab.",
            "- Die DB-Erkennung pollt alle 50 ms. Die Verarbeitungswerte haben dadurch eine Auflösung von etwa ±50 ms.",
            "- p95 ist bei fünf Läufen eine deskriptive Kennzahl, keine Produktions-SLA.",
            "- Die Messung enthält Netzwerk-/Proxy-Latenz und LLM-Varianz; sie ist keine reine GPU- oder Modellzeit.",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate IT50 golden-run latency artifacts."
    )
    parser.add_argument("runs", nargs="+", type=Path, help="Golden-run output dirs")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/golden_run/IT50_LATENCY_REPORT.md"),
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("evaluation/golden_run/IT50_LATENCY_REPORT.json"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    aggregate = aggregate_runs([load_run(path) for path in args.runs])
    args.output.write_text(render_latency_report(aggregate), encoding="utf-8")
    args.json_output.write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Report: {args.output}")
    print(f"JSON: {args.json_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
