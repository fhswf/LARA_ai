"""Validate gold/data files of the classification evaluation (offline)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evaluation.classify_message.scripts.eval_common import (
    DATENSATZ_A_PATH,
    DIFFICULTIES,
    LENGTHS,
    SPAM_SUBTYPES,
    STYLES,
    TYPE_LABELS,
)

KIND_FIELDS = {
    "candidates": (
        "id",
        "text",
        "true_is_spam",
        "true_type",
        "subtype",
        "style",
        "length",
        "difficulty",
    ),
    "spam": (
        "id",
        "text",
        "true_is_spam",
        "true_type",
        "subtype",
        "style",
        "length",
        "difficulty",
    ),
    "mixed": ("id", "text", "true_is_spam", "true_type", "note"),
    "negatives": ("id", "text", "true_type", "category", "source_id"),
}


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_items(items: list[dict], *, kind: str, min_per_subtype: int | None = None) -> list[str]:
    problems: list[str] = []
    fields = KIND_FIELDS[kind]
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    subtype_counts: dict[str, int] = {}
    for index, item in enumerate(items):
        label = f"[{kind} #{index} {item.get('id', '?')}]"
        for field in fields:
            if field not in item:
                problems.append(f"{label} fehlendes Feld: {field}")
        text = item.get("text", "")
        if not isinstance(text, str) or not text.strip():
            problems.append(f"{label} leerer/ungültiger text")
            continue
        if text.strip() in seen_texts:
            problems.append(f"{label} Duplikat (Text bereits in Datei)")
        seen_texts.add(text.strip())
        item_id = item.get("id")
        if item_id in seen_ids:
            problems.append(f"{label} doppelte id")
        seen_ids.add(item_id)
        if kind in ("candidates", "spam"):
            if item.get("subtype") not in SPAM_SUBTYPES:
                problems.append(f"{label} ungültiger subtype: {item.get('subtype')!r}")
            if item.get("style") not in STYLES:
                problems.append(f"{label} ungültiger style: {item.get('style')!r}")
            if item.get("length") not in LENGTHS:
                problems.append(f"{label} ungültige length: {item.get('length')!r}")
            if item.get("difficulty") not in DIFFICULTIES:
                problems.append(f"{label} ungültige difficulty: {item.get('difficulty')!r}")
            if item.get("true_is_spam") is not True:
                problems.append(f"{label} true_is_spam muss true sein")
            subtype_counts[item.get("subtype")] = subtype_counts.get(item.get("subtype"), 0) + 1
        if kind == "mixed":
            if item.get("true_type") not in TYPE_LABELS:
                problems.append(f"{label} ungültiger true_type: {item.get('true_type')!r}")
            if not isinstance(item.get("true_is_spam"), bool):
                problems.append(f"{label} true_is_spam muss bool sein")
        if kind == "negatives":
            if item.get("true_type") not in TYPE_LABELS:
                problems.append(f"{label} ungültiger true_type: {item.get('true_type')!r}")
            if item.get("category") not in ("normal", "hard_negative"):
                problems.append(f"{label} ungültige category: {item.get('category')!r}")
    if min_per_subtype is not None and kind in ("candidates", "spam"):
        missing = [st for st in SPAM_SUBTYPES if subtype_counts.get(st, 0) < min_per_subtype]
        if missing:
            problems.append(
                f"[{kind}] Subtyp-Mindestanzahl {min_per_subtype} verletzt: "
                + ", ".join(f"{st}={subtype_counts.get(st, 0)}" for st in missing)
            )
    return problems


def overlap_with_type_pool(texts: list[str], datensatz_records: list[dict]) -> list[str]:
    pool = {record["text"].strip() for record in datensatz_records}
    return [text for text in texts if text.strip() in pool]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True)
    parser.add_argument("--kind", required=True, choices=sorted(KIND_FIELDS))
    parser.add_argument("--min-per-subtype", type=int, default=None)
    parser.add_argument("--check-type-pool-overlap", action="store_true")
    args = parser.parse_args(argv)

    payload = load_json(Path(args.file))
    items = payload["items"] if isinstance(payload, dict) else payload
    problems = validate_items(items, kind=args.kind, min_per_subtype=args.min_per_subtype)
    if args.check_type_pool_overlap:
        datensatz = load_json(DATENSATZ_A_PATH)
        overlap = overlap_with_type_pool([i["text"] for i in items], datensatz)
        problems.extend(f"Text steht auch im Typ-Pool: {text!r}" for text in overlap)
    if problems:
        print(f"{len(problems)} Problem(e):")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"OK: {len(items)} Items ({args.kind}) ohne Befunde.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
