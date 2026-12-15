"""Select the 300 balanced negatives (incl. hard negatives) from datensatz_A.

Seeded and deterministic; hard negatives (notes with 'hn_pair'/'nd_group')
come first, the rest is a random sample without replacement. Writes a review
proposal (Markdown) and the gold file (provisional until user approval).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from evaluation.classify_message.scripts.eval_common import DATA_DIR, DATENSATZ_A_PATH

HARD_NOTE_MARKERS = ("hn_pair", "nd_group")
N_TARGET = 300
SEED = 42


def load_datensatz(path: Path = DATENSATZ_A_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def unique_legit_texts(records: list[dict]) -> dict[str, dict]:
    """Map text -> first occurrence metadata (source_id, type, count, note)."""
    unique: dict[str, dict] = {}
    for record in records:
        labels = record["labels"]
        if labels.get("true_is_spam"):
            continue
        text = record["text"].strip()
        entry = unique.get(text)
        if entry is None:
            unique[text] = {
                "source_id": record["id"],
                "true_type": labels["true_type"],
                "count": 1,
                "note": record.get("notes", ""),
            }
        else:
            entry["count"] += 1
            if not entry["note"] and record.get("notes"):
                entry["note"] = record["notes"]
    return unique


def select_negatives(
    records: list[dict], n_target: int = N_TARGET, seed: int = SEED
) -> list[dict]:
    unique = unique_legit_texts(records)
    hard = sorted(
        (text, meta)
        for text, meta in unique.items()
        if any(marker in meta["note"] for marker in HARD_NOTE_MARKERS)
    )
    hard_texts = {text for text, _ in hard}
    rest = sorted((text, meta) for text, meta in unique.items() if text not in hard_texts)
    rng = random.Random(seed)
    n_hard = min(len(hard), n_target)
    selected = [(text, meta, "hard_negative") for text, meta in hard[:n_hard]]
    n_rest = n_target - n_hard
    if n_rest > 0:
        selected.extend(
            (text, meta, "normal") for text, meta in rng.sample(rest, min(n_rest, len(rest)))
        )
    items = []
    for index, (text, meta, category) in enumerate(selected, start=1):
        items.append(
            {
                "id": f"N{index:03d}",
                "source_id": meta["source_id"],
                "text": text,
                "true_type": meta["true_type"],
                "category": category,
                "note": meta["note"] if category == "hard_negative" else "",
            }
        )
    return items


def proposal_markdown(items: list[dict]) -> str:
    lines = [
        "# Negativ-Auswahl (Vorschlag, seed 42)",
        "",
        (
            f"Gesamt: {len(items)} Texte — "
            f"hard_negative: {sum(1 for i in items if i['category'] == 'hard_negative')}, "
            f"normal: {sum(1 for i in items if i['category'] == 'normal')}"
        ),
        "",
        "| id | category | true_type | note | text |",
        "|---|---|---|---|---|",
    ]
    for item in items:
        text = item["text"].replace("|", "\\|")
        lines.append(
            f"| {item['id']} | {item['category']} | {item['true_type']} | {item['note']} | {text} |"
        )
    return "\n".join(lines) + "\n"


def write_outputs(items: list[dict], proposals_path: Path, gold_path: Path) -> None:
    proposals_path.write_text(proposal_markdown(items), encoding="utf-8")
    gold_path.write_text(
        json.dumps(
            {"version": "1.0-provisional", "seed": SEED, "items": items},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=N_TARGET)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    records = load_datensatz()
    items = select_negatives(records, n_target=args.n, seed=args.seed)
    write_outputs(items, DATA_DIR / "negatives_proposal.md", DATA_DIR / "gold_negatives.json")
    print(f"{len(items)} Negative geschrieben (proposal + gold_negatives.json).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
