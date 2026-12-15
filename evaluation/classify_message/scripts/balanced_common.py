"""Loader for the balanced 600-item spam/negative evaluation set."""

from __future__ import annotations

from pathlib import Path

from evaluation.classify_message.scripts import eval_common as ec
from evaluation.classify_message.scripts.run_classify_eval import (
    load_gold_items,
    load_type_corrections,
)

EXPECTED_TOTAL = 600
EXPECTED_SPAM = 300
EXPECTED_NEGATIVES = 300
EXPECTED_PER_SUBTYPE = 50
SPAM_SUBTYPES = ec.SPAM_SUBTYPES


class BalancedValidationError(ValueError):
    """Raised when the balanced evaluation set is malformed."""


def _apply_matching_corrections(items: list[dict], data_dir: Path) -> None:
    corrections = load_type_corrections(data_dir / "type_label_corrections.json")
    by_text = {correction["text"]: correction for correction in corrections}
    for item in items:
        correction = by_text.get(item["text"])
        if correction is None:
            continue
        if item["true_type"] != correction["old_true_type"]:
            raise BalancedValidationError(
                f"Korrektur {correction['id']}: erwartet "
                f"{correction['old_true_type']!r}, gefunden "
                f"{item['true_type']!r}"
            )
        item["true_type"] = correction["new_true_type"]


def validate_balanced_items(items: list[dict]) -> None:
    if len(items) != EXPECTED_TOTAL:
        raise BalancedValidationError(
            f"Balanced-Set muss {EXPECTED_TOTAL} Items haben, gefunden {len(items)}"
        )

    spam = [item for item in items if item.get("kind") == "spam"]
    negatives = [item for item in items if item.get("kind") == "negative"]
    if len(spam) != EXPECTED_SPAM or len(negatives) != EXPECTED_NEGATIVES:
        raise BalancedValidationError(
            "Balanced-Set erwartet 300 spam / 300 negative, gefunden "
            f"{len(spam)} / {len(negatives)}"
        )

    ids = [item.get("id") for item in items]
    if len(set(ids)) != len(ids):
        raise BalancedValidationError("Balanced-Set enthält doppelte IDs")

    texts = [str(item.get("text", "")) for item in items]
    if any(not text.strip() for text in texts):
        raise BalancedValidationError("Balanced-Set enthält leere Texte")
    if len(set(texts)) != len(texts):
        raise BalancedValidationError("Balanced-Set enthält doppelte Texte")

    if any(item.get("true_is_spam") is not True for item in spam):
        raise BalancedValidationError("Spam-Items müssen true_is_spam=True haben")
    if any(item.get("true_is_spam") is not False for item in negatives):
        raise BalancedValidationError("Negative-Items müssen true_is_spam=False haben")
    if any(item.get("true_type") not in ("Frage", "Kommentar") for item in negatives):
        raise BalancedValidationError("Negative-Items brauchen einen gültigen true_type")

    counts = {subtype: 0 for subtype in SPAM_SUBTYPES}
    for item in spam:
        subtype = item.get("subtype")
        if subtype not in counts:
            raise BalancedValidationError(f"Unbekannter Spam-Subtyp: {subtype!r}")
        counts[subtype] += 1
    if any(count != EXPECTED_PER_SUBTYPE for count in counts.values()):
        raise BalancedValidationError(
            f"Spam-Subtyp-Verteilung weicht ab: {counts}"
        )


def load_balanced_items(data_dir: Path = ec.DATA_DIR) -> list[dict]:
    items = [
        item
        for item in load_gold_items(Path(data_dir))
        if item["kind"] in ("spam", "negative")
    ]
    _apply_matching_corrections(items, Path(data_dir))
    validate_balanced_items(items)
    return items
