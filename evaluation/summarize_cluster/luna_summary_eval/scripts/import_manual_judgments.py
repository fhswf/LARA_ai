"""Import and validate manual web-UI judge answers.

Parses the answers template filled by the user, validates every judgment with
the same strict rules as the API judge, and merges the entries into
``results/judgments_<variant>.json`` (idempotent; other judges stay untouched).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from evaluation.summarize_cluster.luna_summary_eval.scripts.eval_common import (
    DATA_DIR,
    DIMENSIONS,
    MANUAL_JUDGE_MODEL,
    VARIANT_PROMPTS,
    filter_clusters,
)
from evaluation.summarize_cluster.luna_summary_eval.scripts.export_manual_judging import (
    answers_path_for,
)
from evaluation.summarize_cluster.luna_summary_eval.scripts.run_judges import (
    judgments_path,
    validate_judgment,
)


def parse_answers(text: str) -> dict[str, dict]:
    """Extract one JSON array of judgments from chatty web-UI output."""
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        raise ValueError("kein JSON-Array im Text gefunden")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, list):
        raise TypeError("JSON-Inhalt ist kein Array")
    result: dict[str, dict] = {}
    for number, obj in enumerate(data, start=1):
        if not isinstance(obj, dict) or "cluster_id" not in obj:
            raise ValueError(f"Objekt {number}: cluster_id fehlt")
        cluster_id = obj["cluster_id"]
        if cluster_id in result:
            raise ValueError(f"doppelte cluster_id: {cluster_id}")
        try:
            result[cluster_id] = validate_judgment(obj)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{cluster_id}: {error}") from error
    if not result:
        raise ValueError("keine Urteile im JSON-Array")
    return result


def parse_answers_file(text: str) -> dict[str, dict]:
    """Parse the template: one JSON array per ``## Batch`` section."""
    sections = re.split(r"(?m)^##\s*Batch", text)[1:]
    if not sections:
        raise ValueError("keine '## Batch'-Abschnitte gefunden")
    result: dict[str, dict] = {}
    for section in sections:
        if not section.strip() or "[" not in section:
            continue
        for cluster_id, judgment in parse_answers(section).items():
            if cluster_id in result:
                raise ValueError(f"cluster_id {cluster_id} kommt mehrfach vor")
            result[cluster_id] = judgment
    if not result:
        raise ValueError("keine Urteile in den Batch-Abschnitten")
    return result


def merge_judgments(
    existing: list[dict],
    imported: dict[str, dict],
    judge: str,
) -> list[dict]:
    store = {(entry["cluster_id"], entry["judge"]): entry for entry in existing}
    for cluster_id, judgment in sorted(imported.items()):
        store[(cluster_id, judge)] = {
            "cluster_id": cluster_id,
            "judge": judge,
            "rubric_version": 2,
            "scores": {dim: judgment[dim] for dim in DIMENSIONS},
            "halluzination": judgment["halluzination"],
            "begruendung": judgment["begruendung"],
            "input_tokens": 0,
            "output_tokens": 0,
            "cached": False,
            "source": "manual-web-ui",
        }
    return [store[key] for key in sorted(store)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", type=str, default=MANUAL_JUDGE_MODEL)
    parser.add_argument("--answers", type=str, default=None)
    parser.add_argument("--variant", default="v1", choices=sorted(VARIANT_PROMPTS))
    parser.add_argument("--cluster-ids", nargs="+", default=None)
    args = parser.parse_args()

    answers_path = (
        Path(args.answers)
        if args.answers
        else answers_path_for(args.judge, variant=args.variant)
    )
    data = json.loads((DATA_DIR / "eval_clusters.json").read_text(encoding="utf-8"))
    selected = filter_clusters(data["clusters"], args.cluster_ids)
    expected = {cluster["cluster_id"] for cluster in selected}
    text = answers_path.read_text(encoding="utf-8")
    imported = parse_answers_file(text)

    missing = sorted(expected - set(imported))
    extra = sorted(set(imported) - expected)
    if missing or extra:
        raise SystemExit(f"missing: {missing}\nunknown: {extra}")

    out_path = judgments_path(args.variant)
    existing = (
        json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else []
    )
    merged = merge_judgments(existing, imported, args.judge)
    out_path.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manual = [entry for entry in merged if entry["judge"] == args.judge]
    print(f"{len(manual)} manuelle Urteile -> {out_path} ({len(merged)} gesamt)")


if __name__ == "__main__":
    main()
