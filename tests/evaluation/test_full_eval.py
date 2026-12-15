"""Offline tests for the full 1,864-item reuse evaluation."""

from __future__ import annotations

from collections import Counter

from evaluation.classify_message.scripts import full_common as fc


def _balanced_payload(full_items: list[dict]) -> dict:
    items = []
    for item in full_items:
        if item["kind"] not in ("spam", "negative"):
            continue
        items.append(
            {
                **item,
                "pred_is_spam": item["true_is_spam"],
                "pred_type": (
                    "Kommentar" if item["kind"] == "spam" else item["true_type"]
                ),
                "error": None,
                "latency_ms": 10.0,
                "cache_hit": False,
                "timeout": False,
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "total_tokens": 12,
                    "reasoning_tokens": 0,
                },
            }
        )
    return {"items": items}


def _new_rows(new_items: list[dict]) -> list[dict]:
    rows = []
    for item in new_items:
        rows.append(
            {
                **item,
                "pred_is_spam": item["true_is_spam"],
                "pred_type": item.get("true_type") or "Kommentar",
                "error": None,
                "latency_ms": 20.0,
                "cache_hit": False,
                "timeout": False,
                "usage": {
                    "input_tokens": 20,
                    "output_tokens": 3,
                    "total_tokens": 23,
                    "reasoning_tokens": 0,
                },
            }
        )
    return rows


def test_load_full_items_counts_and_corrections():
    items, conflicts = fc.load_full_items()

    assert len(items) == 1864
    assert conflicts == 0
    counts = Counter(item["kind"] for item in items)
    assert counts == {"type": 1237, "spam": 300, "mixed": 27, "negative": 300}
    assert len({item["id"] for item in items}) == 1864

    corrected = next(
        item for item in items if item["text"] == "2NF check ich ned so richtig"
    )
    assert corrected["true_type"] == "Kommentar"


def test_select_new_items_reuses_600_and_leaves_964():
    full_items, _ = fc.load_full_items()
    reuse_map = fc.build_reuse_map(_balanced_payload(full_items))

    new_items = fc.select_new_items(full_items, reuse_map)

    assert len(new_items) == 964
    new_counts = Counter(item["kind"] for item in new_items)
    assert new_counts == {"type": 937, "mixed": 27}
    assert len(reuse_map["by_id"]) == 600
    assert len(reuse_map["by_negative_text"]) == 300


def test_merge_predictions_covers_all_items_and_reuses_by_text():
    full_items, _ = fc.load_full_items()
    reuse_map = fc.build_reuse_map(_balanced_payload(full_items))
    new_items = fc.select_new_items(full_items, reuse_map)
    merged = fc.merge_predictions(full_items, _new_rows(new_items), reuse_map)

    assert len(merged) == 1864
    assert len({item["id"] for item in merged}) == 1864
    assert all(item["pred_is_spam"] is not None for item in merged)
    assert all(item["pred_type"] is not None for item in merged)

    neg_texts = set(reuse_map["by_negative_text"])
    overlap = next(
        item
        for item in merged
        if item["kind"] == "type" and item["text"] in neg_texts
    )
    assert overlap["source"] == "balanced600"
    assert overlap["source_id"].startswith("N")

    spam = next(item for item in merged if item["kind"] == "spam")
    assert spam["source"] == "balanced600"
    negative = next(item for item in merged if item["kind"] == "negative")
    assert negative["source"] == "balanced600"
    mixed = next(item for item in merged if item["kind"] == "mixed")
    assert mixed["source"] == "new"


def test_unique_measured_rows_dedupes_reused_predictions():
    full_items, _ = fc.load_full_items()
    reuse_map = fc.build_reuse_map(_balanced_payload(full_items))
    new_items = fc.select_new_items(full_items, reuse_map)
    merged = fc.merge_predictions(full_items, _new_rows(new_items), reuse_map)

    rows = fc.unique_measured_rows(merged)

    assert len(rows) == 1564
    assert sum(row["source"] == "new" for row in rows) == 964
    assert sum(row["source"] == "balanced600" for row in rows) == 600


def test_measured_summary_uses_unique_events():
    full_items, _ = fc.load_full_items()
    reuse_map = fc.build_reuse_map(_balanced_payload(full_items))
    new_items = fc.select_new_items(full_items, reuse_map)
    merged = fc.merge_predictions(full_items, _new_rows(new_items), reuse_map)

    summary = fc.measured_summary(merged)

    assert summary["combined"]["latency"]["n_calls"] == 1564
    assert summary["new"]["latency"]["n_calls"] == 964
    assert summary["reused"]["latency"]["n_calls"] == 600
    assert summary["combined"]["tokens"]["total_tokens"] > 0
