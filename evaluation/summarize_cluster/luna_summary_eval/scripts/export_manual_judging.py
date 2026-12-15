"""Export blind judge prompts for the manual web-UI judges.

Builds self-contained batch prompts with the same rubric as the API judge and
creates an answers template. Nothing here talks to an API: the user pastes each
batch into a fresh chat of the respective web UI and copies the JSON array back
into the template.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.summarize_cluster.luna_summary_eval.scripts.eval_common import (
    DATA_DIR,
    MANUAL_JUDGE_MODEL,
    RESULTS_DIR,
    VARIANT_PROMPTS,
    manual_judge_slug,
    user_payload,
)
from evaluation.summarize_cluster.luna_summary_eval.scripts.run_judges import (
    JUDGE_SYSTEM,
    select_summaries,
)

JUDGE_APP_NAMES = {"gemini": "Gemini", "deepseek": "DeepSeek"}


def answers_path_for(
    judge: str,
    variant: str = "v1",
) -> Path:
    """Answers template path for a manual judge, e.g. ``deepseek_answers.md``."""
    folder = f"manual_judging_{variant}"
    return RESULTS_DIR / folder / f"{manual_judge_slug(judge)}_answers.md"


def batch_system() -> str:
    """Judge rubric prompt adapted to one JSON object per case."""
    return JUDGE_SYSTEM.replace(
        "Antworte ausschließlich mit einem JSON-Objekt",
        "Antworte je Fall ausschließlich mit einem JSON-Objekt",
    )


# Same rubric, but one JSON object per case instead of a single answer.
BATCH_SYSTEM = batch_system()


def make_batches(
    entries: list[dict],
    batch_size: int,
    variant: str = "v1",
    cluster_ids: list[str] | None = None,
) -> list[list[dict]]:
    """Summary entries of one variant sorted by cluster_id, chunked into batches."""
    selected = select_summaries(entries, variant, cluster_ids=cluster_ids)
    return [
        selected[index : index + batch_size]
        for index in range(0, len(selected), batch_size)
    ]


def build_batch_prompt(
    batch: list[dict],
    clusters_by_id: dict[str, dict],
) -> str:
    parts = [
        batch_system(),
        "",
        f"Es folgen {len(batch)} unabhängige Fälle. Bewerte jeden Fall einzeln.",
    ]
    for number, entry in enumerate(batch, start=1):
        cluster = clusters_by_id[entry["cluster_id"]]
        texts = [message["text"] for message in cluster["messages"]]
        parts += [
            "",
            f"### Fall {number} (cluster_id: {cluster['cluster_id']})",
            f"GOLD-THEMA: {cluster['topic_label']}",
            "",
            "NACHRICHTEN:",
            user_payload(texts),
            "",
            "ZU BEWERTENDE ZUSAMMENFASSUNG:",
            f'"{entry["summary"]}"',
        ]
    parts += [
        "",
        "### Antwortformat",
        (
            f"Antworte AUSSCHLIESSLICH mit einem JSON-Array mit genau {len(batch)} "
            "Objekten — ein Objekt pro Fall, jedes Objekt mit folgenden Schlüsseln:"
        ),
        (
            '{"cluster_id": "<cluster_id aus dem jeweiligen Fall>", "thema_treue": 1-5, '
            '"abdeckung": 1-5, "praegnanz": 1-5, "erfindungsfreiheit": 1-5, '
            '"sprache": 1-5, "halluzination": true/false, '
            '"begruendung": "max. 2 kurze deutsche Sätze"}'
        ),
        "Kein Text außerhalb des JSON, keine Markdown-Erklärungen.",
    ]
    return "\n".join(parts)


def build_answers_template(n_batches: int, judge: str = MANUAL_JUDGE_MODEL) -> str:
    app = JUDGE_APP_NAMES.get(
        manual_judge_slug(judge), manual_judge_slug(judge).title()
    )
    lines = [
        f"# {app}-Judge-Antworten ({judge})",
        "",
        (
            "Anleitung: Für jeden Batch den kompletten Inhalt der zugehörigen "
            f"Prompt-Datei in einen NEUEN {app}-Chat einfügen. Das JSON-Array "
            "(roher Text, keine Änderungen) direkt unter die passende Überschrift "
            "kopieren. Nicht benötigte Abschnitte leer lassen, nichts löschen."
        ),
        "",
    ]
    for number in range(1, n_batches + 1):
        lines += [f"## Batch {number}", "", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--judge", type=str, default=MANUAL_JUDGE_MODEL)
    parser.add_argument("--variant", default="v1", choices=sorted(VARIANT_PROMPTS))
    parser.add_argument("--cluster-ids", nargs="+", default=None)
    args = parser.parse_args()
    slug = manual_judge_slug(args.judge)

    data = json.loads((DATA_DIR / "eval_clusters.json").read_text(encoding="utf-8"))
    clusters_by_id = {cluster["cluster_id"]: cluster for cluster in data["clusters"]}
    entries = json.loads((RESULTS_DIR / "summaries.json").read_text(encoding="utf-8"))
    batches = make_batches(
        entries,
        args.batch_size,
        variant=args.variant,
        cluster_ids=args.cluster_ids,
    )

    answers_path = answers_path_for(args.judge, variant=args.variant)
    out_dir = answers_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for number, batch in enumerate(batches, start=1):
        path = out_dir / f"{slug}_batch_{number}_prompt.txt"
        path.write_text(
            build_batch_prompt(batch, clusters_by_id),
            encoding="utf-8",
        )
        print(f"{len(batch)} Fälle -> {path}")

    if answers_path.exists():
        print(f"Antwortdatei existiert bereits (nicht überschrieben): {answers_path}")
    else:
        answers_path.write_text(
            build_answers_template(len(batches), judge=args.judge), encoding="utf-8"
        )
        print(f"Antwort-Template -> {answers_path}")


if __name__ == "__main__":
    main()
