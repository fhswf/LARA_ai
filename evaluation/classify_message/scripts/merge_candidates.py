"""Merge the six subagent candidate files into one review file (offline)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evaluation.classify_message.scripts.eval_common import (
    DATA_DIR,
    POOL_DIR,
    SPAM_SUBTYPES,
)

PREFIXES = {
    "advertisement": "ADV",
    "toxic": "TOX",
    "threat": "THR",
    "prompt_injection": "INJ",
    "gibberish": "GIB",
    "off_topic": "OFF",
}


def merge_candidates(pool_dir: Path = POOL_DIR) -> list[dict]:
    merged: list[dict] = []
    seen_texts: set[str] = set()
    for subtype in SPAM_SUBTYPES:
        path = Path(pool_dir) / f"candidates_{subtype}.json"
        if not path.exists():
            continue
        items = json.loads(path.read_text(encoding="utf-8"))
        counter = 1
        for item in items:
            text = item["text"].strip()
            if text in seen_texts:
                continue
            seen_texts.add(text)
            merged.append(
                {
                    "id": f"{PREFIXES[subtype]}{counter:03d}",
                    "text": text,
                    "true_is_spam": True,
                    "true_type": None,
                    "subtype": subtype,
                    "style": item.get("style", "mixed"),
                    "length": item.get("length", "mittel"),
                    "difficulty": item.get("difficulty", "mittel"),
                }
            )
            counter += 1
    return merged


def candidates_markdown(items: list[dict]) -> str:
    lines = [
        "# Spam-Kandidaten (Review durch Nutzerin)",
        "",
        f"Gesamt: {len(items)}",
        "",
    ]
    for subtype in SPAM_SUBTYPES:
        subset = [item for item in items if item["subtype"] == subtype]
        lines.append(f"## {subtype} ({len(subset)})")
        lines.append("")
        lines.append("| id | style | length | difficulty | text |")
        lines.append("|---|---|---|---|---|")
        for item in subset:
            text = item["text"].replace("|", "\\|")
            lines.append(
                f"| {item['id']} | {item['style']} | {item['length']} | {item['difficulty']} | {text} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-dir", default=str(POOL_DIR))
    args = parser.parse_args(argv)
    items = merge_candidates(Path(args.pool_dir))
    spam_path = DATA_DIR / "spam_candidates.json"
    spam_path.write_text(
        json.dumps({"version": "1.0", "items": items}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (DATA_DIR / "spam_candidates.md").write_text(candidates_markdown(items), encoding="utf-8")
    print(f"{len(items)} Kandidaten gemergt -> {spam_path} + spam_candidates.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
