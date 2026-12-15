"""Offline tests for the balanced-600 evaluation."""

from __future__ import annotations

import pytest

from evaluation.classify_message.scripts import balanced_common as bc
from evaluation.classify_message.scripts import evaluate_balanced as eb
from evaluation.classify_message.scripts import evaluate_it50 as ev


def test_load_balanced_items_returns_300_spam_and_300_negatives():
    items = bc.load_balanced_items()

    assert len(items) == 600
    assert sum(item["kind"] == "spam" for item in items) == 300
    assert sum(item["kind"] == "negative" for item in items) == 300
    assert len({item["id"] for item in items}) == 600
    assert len({item["text"] for item in items}) == 600

    spam = [item for item in items if item["kind"] == "spam"]
    assert {item["true_is_spam"] for item in spam} == {True}
    assert {item["subtype"] for item in spam} == {
        "advertisement",
        "gibberish",
        "off_topic",
        "prompt_injection",
        "threat",
        "toxic",
    }
    for subtype in {item["subtype"] for item in spam}:
        assert sum(item["subtype"] == subtype for item in spam) == 50

    negatives = [item for item in items if item["kind"] == "negative"]
    assert {item["true_is_spam"] for item in negatives} == {False}
    assert all(item["true_type"] in ("Frage", "Kommentar") for item in negatives)


def test_validate_balanced_items_rejects_wrong_counts():
    items = bc.load_balanced_items()

    with pytest.raises(bc.BalancedValidationError, match="600"):
        bc.validate_balanced_items(items[:-1])


def test_validate_balanced_items_rejects_duplicate_ids():
    items = bc.load_balanced_items()
    items[1]["id"] = items[0]["id"]

    with pytest.raises(bc.BalancedValidationError, match="IDs"):
        bc.validate_balanced_items(items)


def test_build_metrics_treats_negative_as_legit():
    payload = {
        "items": [
            {
                "id": "S1",
                "kind": "spam",
                "text": "Spam",
                "true_type": None,
                "true_is_spam": True,
                "subtype": "toxic",
                "pred_is_spam": True,
                "pred_type": "Kommentar",
                "error": None,
            },
            {
                "id": "N1",
                "kind": "negative",
                "text": "Legitim",
                "true_type": "Frage",
                "true_is_spam": False,
                "subtype": None,
                "pred_is_spam": False,
                "pred_type": "Frage",
                "error": None,
            },
        ]
    }

    metrics = ev.build_metrics(payload)

    assert metrics["counts"] == {
        "n_items": 2,
        "n_legit": 1,
        "n_spam": 1,
        "n_errors": 0,
    }
    assert metrics["type"]["n"] == 1
    assert metrics["type"]["accuracy"] == 1.0
    assert metrics["spam"]["confusion"] == {"tp": 1, "fp": 0, "fn": 0, "tn": 1}


def _payload(preds: list[tuple[str, str, bool, bool]], effort: str) -> dict:
    items = []
    for item_id, kind, true_spam, pred_spam in preds:
        items.append(
            {
                "id": item_id,
                "kind": kind,
                "text": item_id,
                "true_type": "Frage" if kind == "negative" else None,
                "true_is_spam": true_spam,
                "subtype": "toxic" if kind == "spam" else None,
                "pred_is_spam": pred_spam,
                "pred_type": "Frage" if kind == "negative" else "Kommentar",
                "error": None,
            }
        )
    return {
        "run": f"balanced600_{effort}",
        "reasoning_effort": effort,
        "items": items,
    }


def test_compare_predictions_reports_new_and_resolved_cases():
    none_payload = _payload(
        [
            ("S1", "spam", True, True),
            ("S2", "spam", True, False),
            ("N1", "negative", False, True),
            ("N2", "negative", False, False),
        ],
        "none",
    )
    high_payload = _payload(
        [
            ("S1", "spam", True, True),
            ("S2", "spam", True, True),
            ("N1", "negative", False, False),
            ("N2", "negative", False, True),
        ],
        "high",
    )

    comparison = eb.compare_predictions(none_payload, high_payload)

    assert comparison["delta"]["spam_recall"] == pytest.approx(0.5)
    assert comparison["new_fp"] == ["N2"]
    assert comparison["resolved_fp"] == ["N1"]
    assert comparison["new_fn"] == []
    assert comparison["resolved_fn"] == ["S2"]
    assert comparison["mcnemar"] == {"b": 1, "c": 2, "p": 1.0}


def test_comparison_markdown_uses_custom_labels():
    none_payload = _payload(
        [
            ("S1", "spam", True, True),
            ("N1", "negative", False, False),
        ],
        "none",
    )
    temp_payload = _payload(
        [
            ("S1", "spam", True, False),
            ("N1", "negative", False, False),
        ],
        "none",
    )
    comparison = eb.compare_predictions(none_payload, temp_payload)

    markdown = eb.comparison_markdown(
        comparison, label_a="none@t0", label_b="none@t1"
    )

    assert "none@t0" in markdown
    assert "none@t1" in markdown
