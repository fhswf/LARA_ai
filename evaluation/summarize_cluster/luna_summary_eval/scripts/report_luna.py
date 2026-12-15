"""Build a standalone full-evaluation report for a Luna variant."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import date
from pathlib import Path

from evaluation.summarize_cluster.luna_summary_eval.scripts.aggregate import (
    build_metrics,
    metrics_path,
)
from evaluation.summarize_cluster.luna_summary_eval.scripts.eval_common import (
    DATA_DIR,
    DIMENSIONS,
    EVAL_ROOT,
    JUDGE_MODELS,
    REPO_ROOT,
    RESULTS_DIR,
    SEED,
    SUMMARIZER_MODEL,
    SUMMARIZER_REASONING_EFFORT,
    VARIANT_DISPLAY_NAMES,
    VARIANT_PROMPTS,
    VARIANT_REPORT_SLUGS,
    filter_clusters,
)
from evaluation.summarize_cluster.luna_summary_eval.scripts.run_judges import (
    judgments_path,
)

RUBRIC_DIMENSIONS = (
    ("thema_treue", "Thematreue"),
    ("abdeckung", "Abdeckung"),
    ("praegnanz", "Prägnanz"),
    ("erfindungsfreiheit", "Erfindungsfreiheit"),
    ("sprache", "Sprache"),
)


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _fmt(value, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and math.isnan(value):
        return "—"
    return f"{value:.{digits}f}"


def _rate(value) -> str:
    return f"{value * 100:.0f} %"


def _escape(text: str) -> str:
    return text.replace("|", "\\|")


def _artifact(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def _score_distribution(judgments: list[dict]) -> dict[str, Counter]:
    result: dict[str, Counter] = {}
    for judge in JUDGE_MODELS:
        counts: Counter = Counter()
        for entry in judgments:
            if entry["judge"] != judge:
                continue
            for dim in DIMENSIONS:
                counts[entry["scores"][dim]] += 1
        result[judge] = counts
    return result


def _examples_by_band(rows: list[dict]) -> list[dict]:
    examples = []
    for band in ("2-3", "4-5", "6-7", "8"):
        match = next((row for row in rows if row["band"] == band), None)
        if match is not None:
            examples.append(match)
    return examples


def build_report(
    clusters: list[dict],
    summaries: list[dict],
    judgments: list[dict],
    metrics: dict,
    *,
    created: str,
    data_hash: str,
    variant: str = "v1",
    prompt: str = VARIANT_PROMPTS["v1"],
    display_name: str = "V1",
    title: str | None = None,
) -> str:
    n_clusters = len(clusters)
    cluster_ids = {cluster["cluster_id"] for cluster in clusters}
    selected_summaries = [
        entry
        for entry in summaries
        if entry.get("variant") == variant and entry["cluster_id"] in cluster_ids
    ]
    selected_judgments = [
        entry for entry in judgments if entry["cluster_id"] in cluster_ids
    ]
    overall = metrics["overall"]
    distribution = _score_distribution(selected_judgments)
    judgments_file = judgments_path(variant)
    metrics_file = metrics_path(variant)
    manual_folder = RESULTS_DIR / f"manual_judging_{variant}"
    lines = [
        title or f"# {display_name}-Volltest mit gpt-6-luna",
        "",
        (
            f"**Stand:** {created} · **Modell:** `{SUMMARIZER_MODEL}` · "
            f"**Reasoning: `{SUMMARIZER_REASONING_EFFORT}`** · Temperatur 0"
        ),
        (
            "**Rubrik:** 2 · **Bewertungslogik:** "
            "[`BEWERTUNGSLOGIK.md`](BEWERTUNGSLOGIK.md)"
        ),
        "",
        "## Umfang",
        "",
        (
            f"Dieser Report dokumentiert ausschließlich den {display_name}-Lauf mit Luna "
            f"auf {n_clusters} stratifizierten Gold-Clustern."
        ),
        "",
        (
            f"- Datenbasis: `data/eval_clusters.json` (Seed {SEED}, "
            f"{n_clusters} Cluster, SHA256 `{data_hash}`)"
        ),
        f"- Prompt: {display_name} (SHA256 `{_prompt_hash(prompt)}`)",
        (
            f"- Ergebnis: {len(selected_summaries)} Summaries und "
            f"{len(selected_judgments)} Urteile"
        ),
        (
            "- Judges: `openai/gpt-4o` (API), `google/gemini-3.8-flash` "
            "(Web-UI, manuell), `deepseek/deepseek-v4.1-flash` (Web-UI, manuell)"
        ),
        "",
        f"## Prompt {display_name}",
        "",
        f"> {prompt}",
        "",
        "## Ergebnisse",
        "",
        "### Überblick",
        "",
        "| Kennzahl | Wert |",
        "| --- | ---: |",
        f"| Cluster | {n_clusters} |",
        (
            f"| Wörter Ø / Median / min–max | "
            f"{_fmt(overall['len_words']['mean'])} / "
            f"{_fmt(overall['len_words']['median'])} / "
            f"{_fmt(overall['len_words']['min'], 0)}–"
            f"{_fmt(overall['len_words']['max'], 0)} |"
        ),
        f"| Genau 1 Satz | {_rate(overall['one_sentence_rate'])} |",
        f"| Wörter ≤ 25 | {_rate(overall['short_ok_25_rate'])} |",
        f"| Wörter ≤ 30 | {_rate(overall['short_ok_30_rate'])} |",
        (
            f"| Halluzination (mind. 1 Judge / alle Judges) | "
            f"{_rate(overall['halluzination_rate_any'])} / "
            f"{_rate(overall['halluzination_rate_all'])} |"
        ),
    ]
    for dim, label in RUBRIC_DIMENSIONS:
        values = overall[f"judge_mean_{dim}"]
        lines.append(f"| Judge-Mittel {label} | {_fmt(values['mean'], 2)} |")

    lines += [
        "",
        "### Länge und Clustergröße",
        "",
        (
            "| Band (Nachrichten) | n | Wörter Ø | Wörter ≤ 25 | Wörter ≤ 30 "
            "| 1 Satz | Judge Abdeckung Ø |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for band in ("2-3", "4-5", "6-7", "8"):
        values = metrics["bands"].get(band)
        if values is None:
            continue
        lines.append(
            f"| {band} | {values['n']} | {_fmt(values['len_words']['mean'])} "
            f"| {_rate(values['short_ok_25_rate'])} "
            f"| {_rate(values['short_ok_30_rate'])} "
            f"| {_rate(values['one_sentence_rate'])} "
            f"| {_fmt(values['judge_mean_abdeckung']['mean'], 2)} |"
        )

    lines += [
        "",
        "### Judge-Ergebnisse",
        "",
        (
            "Notenverteilung über alle Bewertungszellen je Judge (5 Dimensionen × "
            f"{n_clusters} Cluster):"
        ),
        "",
        "| Judge | 1 | 2 | 3 | 4 | 5 | Halluzinationen |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for judge in JUDGE_MODELS:
        counts = distribution[judge]
        flagged = sum(
            1
            for entry in selected_judgments
            if entry["judge"] == judge and entry["halluzination"]
        )
        lines.append(
            f"| {judge} | {counts.get(1, 0)} | {counts.get(2, 0)} "
            f"| {counts.get(3, 0)} | {counts.get(4, 0)} | {counts.get(5, 0)} "
            f"| {flagged} |"
        )

    lines += ["", "### Halluzinationsflags", ""]
    hallucination_flags = [
        entry for entry in selected_judgments if entry["halluzination"]
    ]
    if hallucination_flags:
        lines += [
            "| Cluster | Judge | Begründung |",
            "| --- | --- | --- |",
        ]
        for entry in hallucination_flags:
            lines.append(
                f"| {entry['cluster_id']} | {entry['judge']} "
                f"| {_escape(entry['begruendung'])} |"
            )
    else:
        lines.append("Keine Halluzinationen geflaggt.")

    lines += [
        "",
        "### Agreement zwischen den Judges",
        "",
        "| Dimension | exakt | ±1 Note | MAD | Spearman |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for dim, label in RUBRIC_DIMENSIONS:
        values = metrics["agreement"][dim]
        lines.append(
            f"| {label} | {_rate(values['exact'])} | {_rate(values['within_one'])} "
            f"| {_fmt(values['mad'], 2)} | {_fmt(values['spearman'], 2)} |"
        )
    hallucination = metrics["agreement"]["halluzination"]
    lines += [
        (
            f"| Halluzination | {_rate(hallucination['exact_agreement'])} exakt "
            f"| — | — | {hallucination['n_flagged_any']} geflaggt "
            f"(mind. 1 Judge), {hallucination['n_flagged_all']} (alle Judges) |"
        ),
        "",
        "— = nicht definiert (konstante Noten).",
        "",
        "### Beispiel-Summaries (je Band eine)",
        "",
        "| Band | Cluster | Thema | Wörter | Summary |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for row in _examples_by_band(metrics["clusters"]):
        lines.append(
            f"| {row['band']} | {row['cluster_id']} | {_escape(row['topic_label'])} "
            f"| {row['len_words']} | „{_escape(row['summary'])}“ |"
        )

    lines += [
        "",
        "## Diskussion & Limitationen",
        "",
        (
            "- **Keine Gold-Summaries:** Es gibt keinen menschengeschriebenen "
            "Referenztext; die Rubrik-Urteile der drei Judge-Familien sind die "
            "Primärmetrik."
        ),
        (
            "- **Notenkompression:** Die Rubrik differenziert erst bei sichtbar "
            "schlechteren Texten; die ±1-Einigkeit kann daher hoch sein, während "
            "die Rangkorrelation moderat bleibt."
        ),
        (
            "- **Längen-Heuristiken:** Wörter zählen per Leerzeichen, Satzzählung "
            "basiert auf Satzzeichen; beides sind Heuristiken, keine linguistische "
            "Analyse."
        ),
        (
            "- **Zwei manuelle Web-UI-Judges:** Für Gemini und DeepSeek gibt es "
            "keine temperature=0-Kontrolle, keine Tokenaufzeichnung und keine "
            "API-Version-Pin; Blindheit und Rubrikidentität wurden über validierte "
            "Batch-Prompts sichergestellt."
        ),
        (
            "- **Judge 1 per API:** GPT-4o läuft mit Temperatur 0 und JSON-Modus; "
            "die Urteile werden vor dem Speichern streng validiert."
        ),
        "",
        "## Artefakte",
        "",
        f"- Summaries: `{_artifact(RESULTS_DIR / 'summaries.json')}`",
        f"- Urteile: `{_artifact(judgments_file)}`",
        (
            f"- Metriken: `{_artifact(metrics_file)}` "
            f"und `{_artifact(metrics_file.with_suffix('.csv'))}`"
        ),
        f"- Manuelle Batches: `{_artifact(manual_folder)}`",
    ]
    return "\n".join(lines) + "\n"


def report_path_for(variant: str) -> Path:
    return EVAL_ROOT / f"{VARIANT_REPORT_SLUGS[variant]}_REPORT_LUNA.md"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--created", default=date.today().isoformat())
    parser.add_argument("--variant", default="v1", choices=sorted(VARIANT_PROMPTS))
    parser.add_argument("--cluster-ids", nargs="+", default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    display_name = VARIANT_DISPLAY_NAMES[args.variant]
    prompt = VARIANT_PROMPTS[args.variant]
    out_path = args.out or report_path_for(args.variant)
    data = json.loads((DATA_DIR / "eval_clusters.json").read_text(encoding="utf-8"))
    clusters = filter_clusters(data["clusters"], args.cluster_ids)
    summaries = json.loads((RESULTS_DIR / "summaries.json").read_text(encoding="utf-8"))
    judgments = json.loads(
        judgments_path(args.variant).read_text(encoding="utf-8")
    )
    data_hash = hashlib.sha256(
        (DATA_DIR / "eval_clusters.json").read_bytes()
    ).hexdigest()
    metrics = build_metrics(
        clusters,
        summaries,
        judgments,
        variant=args.variant,
    )
    report = build_report(
        clusters,
        summaries,
        judgments,
        metrics,
        created=args.created,
        data_hash=data_hash,
        variant=args.variant,
        prompt=prompt,
        display_name=display_name,
        title=args.title,
    )
    out_path.write_text(report, encoding="utf-8")
    print(f"Report -> {out_path}")


if __name__ == "__main__":
    main()
