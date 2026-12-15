"""Markdown report rendering for golden-run results."""

from __future__ import annotations

from typing import Any


def _value(mapping: Any, *keys: str, default: Any = None) -> Any:
    current = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "ja" if value else "nein"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: Any) -> str:
    if value is None:
        return "–"
    return f"{float(value) * 100:.1f}%"


def _cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _table(lines: list[str], rows: list[tuple[str, Any]]) -> None:
    lines.extend(["| Feld | Wert |", "|---|---|"])
    for label, value in rows:
        lines.append(f"| {_cell(label)} | {_cell(value)} |")
    lines.append("")


def render_markdown_report(report: dict, meta: dict) -> str:
    """Render a human-readable markdown report."""
    session_id = report.get("session_id") or meta.get("session_id") or "unknown"
    status = report.get("status", "unknown")
    settings = _value(meta, "production", "settings", default={}) or {}
    app = meta.get("app", {}) if isinstance(meta, dict) else {}
    git = meta.get("git", {}) if isinstance(meta, dict) else {}

    lines: list[str] = [
        f"# Golden Run — {session_id}",
        "",
        f"Status: **{status}**",
        "",
        "## Lauf",
        "",
    ]
    _table(
        lines,
        [
            ("Gestartet", meta.get("started_at", "–")),
            ("Beendet", meta.get("finished_at", "–")),
            ("Dauer (s)", _fmt(meta.get("duration_seconds"), 1)),
            ("Datensatz", meta.get("dataset_path", "–")),
            ("Datensatz-SHA256", meta.get("dataset_sha256", "–")),
            ("Generator-Prompt", meta.get("prompt_path") or "–"),
            ("Prompt-SHA256", meta.get("prompt_sha256") or "–"),
            ("App-Session", app.get("session_id", "–")),
            ("App-URL", app.get("base_url", "–")),
            ("DB", app.get("database_path", "–")),
            ("Server-Log", app.get("server_log", "–")),
            ("Git-Commit", git.get("commit", "–")),
            ("Git-Branch", git.get("branch", "–")),
            ("Git-Dirty", _fmt(bool(git.get("dirty")))),
            ("LLM-Modell", settings.get("LLM_MODEL_NAME", "–")),
            ("Embedding-Modell", settings.get("EMBEDDING_MODEL", "–")),
            ("Clustering-Threshold", settings.get("CLUSTER_SIMILARITY_THRESHOLD", "–")),
            ("Scheduler-Poll (s)", settings.get("SCHEDULER_POLL_INTERVAL_SECONDS", "–")),
            (
                "Klassifikationsprompt",
                _value(meta, "production", "classification_prompt_version", default="–"),
            ),
            (
                "Summary-Prompt",
                _value(meta, "production", "summary_prompt_version", default="–"),
            ),
            (
                "LLM-Gateway-SHA256",
                _value(meta, "production", "llm_gateway_sha256", default="–"),
            ),
        ],
    )

    counts = report.get("counts", {})
    lines.extend(["## Mengen", ""])
    _table(
        lines,
        [
            ("Datensatz gesamt", counts.get("dataset_total", "–")),
            ("Datensatz legitim", counts.get("dataset_legit", "–")),
            ("Datensatz Spam", counts.get("dataset_spam", "–")),
            ("DB gesamt", counts.get("db_total", "–")),
            ("Verarbeitet", counts.get("processed", "–")),
            ("Sichtbar", counts.get("visible", "–")),
            ("Sichtbar legitim", counts.get("visible_legit", "–")),
            ("Sichtbar Spam", counts.get("visible_spam", "–")),
        ],
    )

    classification = report.get("classification", {})
    lines.extend(["## Klassifikation", ""])
    _table(
        lines,
        [
            ("TP", classification.get("tp", "–")),
            ("FP", classification.get("fp", "–")),
            ("TN", classification.get("tn", "–")),
            ("FN", classification.get("fn", "–")),
            ("Precision", _fmt(classification.get("precision"), 3)),
            ("Recall", _fmt(classification.get("recall"), 3)),
            ("F1", _fmt(classification.get("f1"), 3)),
            (
                "Typ-Accuracy (legitim)",
                _fmt(classification.get("type_accuracy_legit"), 3),
            ),
            (
                "Typ-Accuracy (sichtbar)",
                _fmt(classification.get("type_accuracy_visible"), 3),
            ),
            ("False Positives", ", ".join(classification.get("false_positives", [])) or "–"),
            ("False Negatives", ", ".join(classification.get("false_negatives", [])) or "–"),
        ],
    )
    type_mismatches = classification.get("type_mismatches", [])
    if type_mismatches:
        lines.extend(
            [
                "### Typ-Mismatches",
                "",
                "| Nachricht | Erwartet | Vorhergesagt | Sichtbar |",
                "|---|---|---|---|",
            ]
        )
        for mismatch in type_mismatches:
            lines.append(
                "| "
                + " | ".join(
                    [
                        _cell(mismatch.get("dataset_id")),
                        _cell(mismatch.get("expected")),
                        _cell(mismatch.get("predicted")),
                        _cell(_fmt(mismatch.get("visible"))),
                    ]
                )
                + " |"
            )
        lines.append("")

    clustering = report.get("clustering", {})
    lines.extend(["## Clustering", ""])
    _table(
        lines,
        [
            ("ARI", _fmt(clustering.get("ari"), 3)),
            ("NMI", _fmt(clustering.get("nmi"), 3)),
            ("AMI", _fmt(clustering.get("ami"), 3)),
            ("Purity", _fmt(clustering.get("purity"), 3)),
            ("Typ-Purity", _fmt(clustering.get("type_purity"), 3)),
            ("Topic-Coverage", _pct(clustering.get("topic_coverage"))),
            ("Bewertete Nachrichten", clustering.get("evaluated_messages", "–")),
            ("Cluster", clustering.get("cluster_count", "–")),
            ("Singleton-Cluster", clustering.get("singleton_clusters", "–")),
            ("Singleton-Rate", _pct(clustering.get("singleton_rate"))),
            ("Unclustered", ", ".join(clustering.get("unclustered", [])) or "–"),
            (
                "Fehlende Cluster-Zeilen",
                ", ".join(str(value) for value in clustering.get("missing_cluster_rows", []))
                or "–",
            ),
        ],
    )

    split_topics = clustering.get("split_topics", [])
    merged_clusters = clustering.get("merged_clusters", [])
    lines.extend(["## Clustering-Diagnose", ""])
    _table(
        lines,
        [
            ("Cluster-Delta", clustering.get("cluster_count_delta", "–")),
            ("Split-Topics", len(split_topics)),
            ("Gemischte Cluster", len(merged_clusters)),
            (
                "Singleton-Cluster",
                ", ".join(
                    str(value)
                    for value in clustering.get("singleton_cluster_ids", [])
                )
                or "–",
            ),
        ],
    )
    if split_topics:
        lines.extend(
            [
                "### Split-Topics",
                "",
                "| Topic | Cluster | Größe |",
                "|---:|---|---:|",
            ]
        )
        for split in split_topics:
            for cluster in split.get("clusters", []):
                lines.append(
                    f"| {_cell(split.get('topic_id'))} | "
                    f"{_cell(cluster.get('cluster_id'))} | "
                    f"{_cell(cluster.get('size'))} |"
                )
        lines.append("")
    if merged_clusters:
        lines.extend(
            [
                "### Gemischte Cluster",
                "",
                "| Cluster | Größe | Topics | Typen | Purity | Mitglieder |",
                "|---:|---:|---|---|---:|---|",
            ]
        )
        for merged in merged_clusters:
            lines.append(
                "| "
                + " | ".join(
                    [
                        _cell(merged.get("cluster_id")),
                        _cell(merged.get("size")),
                        _cell(merged.get("topics")),
                        _cell(merged.get("types")),
                        _cell(_fmt(merged.get("purity"), 3)),
                        _cell("/".join(merged.get("member_ids", []))),
                    ]
                )
                + " |"
            )
        lines.append("")
    if not split_topics and not merged_clusters:
        lines.extend(["Keine Split-/Merge-Diagnose.", ""])

    summaries = report.get("summaries", {})
    lines.extend(["## Zusammenfassungen", ""])
    _table(
        lines,
        [
            ("Cluster", summaries.get("cluster_count", "–")),
            ("Vorhanden", summaries.get("present", "–")),
            ("Fehlend", summaries.get("missing", "–")),
            ("Fallback", summaries.get("fallback", "–")),
            ("≤ 30 Wörter", _pct(summaries.get("strict_ok_rate"))),
            ("≤ 33 Wörter", _pct(summaries.get("tolerance_ok_rate"))),
            ("Max. Wörter", summaries.get("max_words", "–")),
            ("Ø Wörter", _fmt(summaries.get("mean_words"), 1)),
            (
                "Key-Point-Abdeckung (Content v2)",
                _pct(summaries.get("key_point_coverage_rate")),
            ),
            (
                "Key-Point-Abdeckung (Legacy)",
                _pct(summaries.get("legacy_key_point_coverage_rate")),
            ),
            ("Bedeutsame Summaries", summaries.get("meaningful_count", "–")),
            ("Bedeutsam-Rate", _pct(summaries.get("meaningful_rate"))),
            ("Singleton-Summaries", summaries.get("singleton_count", "–")),
        ],
    )

    streams = report.get("streams")
    if isinstance(streams, dict):
        lines.extend(["## Streams", ""])
        _table(
            lines,
            [
                ("Dashboard-Updates", streams.get("dashboard_updates", "–")),
                ("Dashboard-Nachrichten", streams.get("dashboard_messages", "–")),
                ("Student-Nachrichten", streams.get("student_messages", "–")),
                ("Spam im Student-Stream", streams.get("student_spam_leaks", "–")),
                ("Vote-Sync (Student)", streams.get("student_vote_sync", "–")),
                ("Vote-Sync (Dashboard)", streams.get("dashboard_vote_sync", "–")),
            ],
        )

    votes = report.get("votes", {})
    timing = report.get("timing", {})
    lines.extend(["## Votes und Timing", ""])
    _table(
        lines,
        [
            ("Votes gesamt", votes.get("total", "–")),
            ("Nachrichten mit Votes", votes.get("messages_with_votes", "–")),
            ("Votes sichtbar", votes.get("on_visible_messages", "–")),
            ("Votes versteckt", votes.get("on_hidden_messages", "–")),
            ("Batches", timing.get("batches", "–")),
            ("Batch-Zeit gesamt (s)", _fmt(timing.get("total_seconds"), 1)),
            ("Batch-Zeit Ø (s)", _fmt(timing.get("mean_seconds"), 1)),
            ("Batch-Zeit max (s)", _fmt(timing.get("max_seconds"), 1)),
            ("Batch-Zeit min (s)", _fmt(timing.get("min_seconds"), 1)),
        ],
    )

    latency = report.get("latency", {})
    if latency.get("samples"):
        lines.extend(["## Latenz pro Nachricht", ""])
        lines.extend(
            [
                "| Stufe | n | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for label, key in (
            ("POST → HTTP 201", "post_response"),
            ("POST → verarbeitet", "processing"),
            ("POST → Student sichtbar", "student_visible"),
            ("POST → Dashboard-Cluster sichtbar", "dashboard_visible"),
        ):
            stats = latency.get("stages", {}).get(key, {})
            lines.append(
                f"| {label} | {stats.get('n', 0)} | "
                f"{_fmt(stats.get('mean_ms'), 1)} | "
                f"{_fmt(stats.get('p50_ms'), 1)} | "
                f"{_fmt(stats.get('p95_ms'), 1)} | "
                f"{_fmt(stats.get('max_ms'), 1)} |"
            )
        lines.append("")

    issues = report.get("issues", [])
    lines.extend(["## Auffälligkeiten", ""])
    if issues:
        lines.extend(f"- {issue}" for issue in issues)
    else:
        lines.append("Keine Auffälligkeiten.")
    lines.append("")

    errors = report.get("errors", [])
    if errors:
        lines.extend(["## Runner-Fehler", ""])
        lines.extend(f"- {error}" for error in errors)
        lines.append("")

    cluster_reports = summaries.get("clusters", [])
    lines.extend(["## Cluster im Detail", ""])
    if not cluster_reports:
        lines.append("Keine Cluster.")
        lines.append("")
    else:
        lines.extend(
            [
                "| Cluster | Typ | Größe | Wörter | ≤ 30 | Bedeutsam | Key-Points | Summary |",
                "|---|---|---:|---:|---|---|---|---|",
            ]
        )
        for cluster in cluster_reports:
            covered = len(cluster.get("covered_key_points", []))
            total = len(cluster.get("key_points", []))
            lines.append(
                "| "
                + " | ".join(
                    [
                        _cell(cluster.get("cluster_id")),
                        _cell(cluster.get("type")),
                        _cell(cluster.get("size")),
                        _cell(cluster.get("words")),
                        _cell(_fmt(cluster.get("strict_ok"))),
                        _cell(_fmt(cluster.get("meaningful"))),
                        f"{covered}/{total}",
                        _cell(cluster.get("summary")),
                    ]
                )
                + " |"
            )
        lines.append("")

    lines.extend(["## Key-Point-Evidenz", ""])
    evidence_rows = [
        (cluster, evidence)
        for cluster in cluster_reports
        for evidence in cluster.get("key_point_evidence", [])
    ]
    if not evidence_rows:
        lines.extend(["Keine Key-Point-Evidenz vorhanden.", ""])
    else:
        lines.extend(
            [
                "| Cluster | Key-Point | Covered | Matched | Missing | Required |",
                "|---|---|---|---|---|---:|",
            ]
        )
        for cluster, evidence in evidence_rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        _cell(cluster.get("cluster_id")),
                        _cell(evidence.get("key_point")),
                        _cell(_fmt(evidence.get("covered"))),
                        _cell(", ".join(evidence.get("matched_tokens", [])) or "–"),
                        _cell(", ".join(evidence.get("missing_tokens", [])) or "–"),
                        _cell(evidence.get("required_matches")),
                    ]
                )
                + " |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
