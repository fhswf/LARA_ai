"""Helpers for the full 1,864-item eval with balanced-600 reuse."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from evaluation.classify_message.scripts import eval_common as ec
from evaluation.classify_message.scripts import evaluate_it50 as ev
from evaluation.classify_message.scripts.run_classify_eval import (
    apply_type_corrections,
    load_datensatz,
    load_gold_items,
    load_type_corrections,
    load_type_items,
)

EXPECTED_TOTAL = 1864
EXPECTED_TYPE = 1237
EXPECTED_SPAM = 300
EXPECTED_MIXED = 27
EXPECTED_NEGATIVES = 300

FULL_RESULTS_DIR = ec.RESULTS_DIR / "full1864"


class FullValidationError(ValueError):
    """Raised when the full evaluation set or merge is inconsistent."""


def load_full_items(data_dir: Path = ec.DATA_DIR) -> tuple[list[dict], int]:
    type_items, type_conflicts = load_type_items(load_datensatz())
    items = type_items + load_gold_items(Path(data_dir))
    apply_type_corrections(
        items, load_type_corrections(Path(data_dir) / "type_label_corrections.json")
    )
    validate_full_items(items)
    return items, type_conflicts


def validate_full_items(items: list[dict]) -> None:
    if len(items) != EXPECTED_TOTAL:
        raise FullValidationError(
            f"Full-Set muss {EXPECTED_TOTAL} Items haben, gefunden {len(items)}"
        )
    counts = Counter(item.get("kind") for item in items)
    expected = {
        "type": EXPECTED_TYPE,
        "spam": EXPECTED_SPAM,
        "mixed": EXPECTED_MIXED,
        "negative": EXPECTED_NEGATIVES,
    }
    if dict(counts) != expected:
        raise FullValidationError(f"Full-Set Kinds weichen ab: {dict(counts)}")
    ids = [item.get("id") for item in items]
    if len(set(ids)) != len(ids):
        raise FullValidationError("Full-Set enthält doppelte IDs")
    if any(not str(item.get("text", "")).strip() for item in items):
        raise FullValidationError("Full-Set enthält leere Texte")


def build_reuse_map(payload: dict) -> dict[str, dict]:
    """Build ID and negative-text lookup tables from balanced-600 predictions."""
    by_id: dict[str, dict] = {}
    by_negative_text: dict[str, dict] = {}
    for item in payload.get("items", []):
        if item.get("error") is not None:
            continue
        if item.get("kind") not in ("spam", "negative"):
            continue
        by_id[item["id"]] = item
        if item.get("kind") == "negative":
            by_negative_text[item["text"]] = item
    return {"by_id": by_id, "by_negative_text": by_negative_text}


def select_new_items(full_items: list[dict], reuse_map: dict[str, dict]) -> list[dict]:
    by_id = reuse_map["by_id"]
    by_negative_text = reuse_map["by_negative_text"]
    selected = []
    for item in full_items:
        if item["kind"] in ("spam", "negative") and item["id"] in by_id:
            continue
        if item["kind"] == "type" and item["text"] in by_negative_text:
            continue
        selected.append(item)
    return selected


def _source_for(item: dict, reuse_map: dict[str, dict]) -> tuple[dict | None, str, str | None]:
    by_id = reuse_map["by_id"]
    by_negative_text = reuse_map["by_negative_text"]
    if item["kind"] in ("spam", "negative") and item["id"] in by_id:
        return by_id[item["id"]], "balanced600", item["id"]
    if item["kind"] == "type" and item["text"] in by_negative_text:
        source = by_negative_text[item["text"]]
        return source, "balanced600", source["id"]
    return None, "new", item["id"]


def merge_predictions(
    full_items: list[dict], new_rows: list[dict], reuse_map: dict[str, dict]
) -> list[dict]:
    new_by_id = {row["id"]: row for row in new_rows}
    merged = []
    for item in full_items:
        source, source_label, source_id = _source_for(item, reuse_map)
        if source is None:
            source = new_by_id.get(item["id"])
        if source is None:
            raise FullValidationError(f"Keine Prediction für {item['id']}")
        merged.append(
            {
                **item,
                "pred_is_spam": source.get("pred_is_spam"),
                "pred_type": source.get("pred_type"),
                "error": source.get("error"),
                "latency_ms": source.get("latency_ms"),
                "cache_hit": source.get("cache_hit", False),
                "usage": source.get("usage"),
                "timeout": source.get("timeout", False),
                "source": source_label,
                "source_id": source_id,
            }
        )
    return merged


def unique_measured_rows(merged_items: list[dict]) -> list[dict]:
    """Return one row per unique measured prediction event."""
    seen: set[str] = set()
    rows = []
    for item in merged_items:
        key = item.get("source_id") or item["id"]
        if key in seen:
            continue
        seen.add(key)
        rows.append(item)
    return rows


def _block(rows: list[dict]) -> dict:
    return {"latency": ev.latency_stats(rows), "tokens": ev.token_stats(rows)}


def measured_summary(merged_items: list[dict]) -> dict:
    rows = unique_measured_rows(merged_items)
    new_rows = [row for row in rows if row.get("source") == "new"]
    reused_rows = [row for row in rows if row.get("source") == "balanced600"]
    return {
        "combined": _block(rows),
        "new": _block(new_rows),
        "reused": _block(reused_rows),
    }
