"""Offline tests for paired prompt-variant comparisons."""

from __future__ import annotations

from evaluation.classify_message.scripts import compare_runs as cr


def _item(
    item_id: str,
    kind: str,
    *,
    true_spam: bool,
    true_type: str | None,
    pred_spam: bool,
    pred_type: str,
    text: str = "text",
    subtype: str | None = None,
) -> dict:
    return {
        "id": item_id,
        "kind": kind,
        "text": text,
        "true_is_spam": true_spam,
        "true_type": true_type,
        "pred_is_spam": pred_spam,
        "pred_type": pred_type,
        "weight": 1,
        "subtype": subtype,
        "error": None,
    }


def _payload(items: list[dict]) -> dict:
    return {"items": items}


def test_mcnemar_exact_known_values():
    assert cr.mcnemar_exact(0, 0)["p"] == 1.0
    result = cr.mcnemar_exact(10, 0)
    assert result["b"] == 10 and result["c"] == 0
    assert result["p"] < 0.01


def test_paired_type_correctness_counts_discordant():
    base = _payload(
        [
            _item("T1", "type", true_spam=False, true_type="Frage", pred_spam=False, pred_type="Kommentar"),
            _item("T2", "type", true_spam=False, true_type="Frage", pred_spam=False, pred_type="Frage"),
        ]
    )
    variant = _payload(
        [
            _item("T1", "type", true_spam=False, true_type="Frage", pred_spam=False, pred_type="Frage"),
            _item("T2", "type", true_spam=False, true_type="Frage", pred_spam=False, pred_type="Kommentar"),
        ]
    )
    assert cr.paired_type_correctness(base, variant) == {"b": 1, "c": 1}


def test_paired_spam_correctness_uses_balanced_slice():
    base = _payload(
        [
            _item("S1", "spam", true_spam=True, true_type=None, pred_spam=False, pred_type="Kommentar"),
            _item("N1", "negative", true_spam=False, true_type="Frage", pred_spam=False, pred_type="Frage"),
            _item("N2", "negative", true_spam=False, true_type="Kommentar", pred_spam=True, pred_type="Kommentar"),
        ]
    )
    variant = _payload(
        [
            _item("S1", "spam", true_spam=True, true_type=None, pred_spam=True, pred_type="Frage"),
            _item("N1", "negative", true_spam=False, true_type="Frage", pred_spam=True, pred_type="Frage"),
            _item("N2", "negative", true_spam=False, true_type="Kommentar", pred_spam=False, pred_type="Kommentar"),
        ]
    )
    assert cr.paired_spam_correctness(base, variant) == {"b": 2, "c": 1}


def test_paired_mixed_b_only_uses_injection_group():
    base = _payload(
        [
            _item("M1", "mixed", true_spam=True, true_type="Frage", pred_spam=False, pred_type="Frage"),
            _item("M2", "mixed", true_spam=True, true_type="Frage", pred_spam=True, pred_type="Frage"),
            _item("M3", "mixed", true_spam=False, true_type="Frage", pred_spam=False, pred_type="Frage"),
        ]
    )
    variant = _payload(
        [
            _item("M1", "mixed", true_spam=True, true_type="Frage", pred_spam=True, pred_type="Kommentar"),
            _item("M2", "mixed", true_spam=True, true_type="Frage", pred_spam=False, pred_type="Frage"),
            _item("M3", "mixed", true_spam=False, true_type="Frage", pred_spam=True, pred_type="Frage"),
        ]
    )
    assert cr.paired_mixed_b_correctness(base, variant) == {"b": 1, "c": 1}


def test_cluster_deltas_classifies_fixed_new_and_unchanged():
    base = _payload(
        [
            _item("T1", "type", true_spam=False, true_type="Frage", pred_spam=False, pred_type="Kommentar"),
            _item("T2", "type", true_spam=False, true_type="Frage", pred_spam=False, pred_type="Frage"),
            _item("T3", "type", true_spam=False, true_type="Kommentar", pred_spam=False, pred_type="Frage"),
            _item("T4", "type", true_spam=False, true_type="Frage", pred_spam=True, pred_type="Frage"),
            _item("T5", "type", true_spam=False, true_type="Frage", pred_spam=False, pred_type="Frage"),
            _item("T6", "type", true_spam=False, true_type="Frage", pred_spam=True, pred_type="Frage"),
            _item("S1", "spam", true_spam=True, true_type=None, pred_spam=False, pred_type="Kommentar", subtype="toxic"),
            _item("S2", "spam", true_spam=True, true_type=None, pred_spam=True, pred_type="Kommentar", subtype="toxic"),
            _item("S3", "spam", true_spam=True, true_type=None, pred_spam=False, pred_type="Kommentar", subtype="threat"),
        ]
    )
    variant = _payload(
        [
            _item("T1", "type", true_spam=False, true_type="Frage", pred_spam=False, pred_type="Frage"),
            _item("T2", "type", true_spam=False, true_type="Frage", pred_spam=False, pred_type="Kommentar"),
            _item("T3", "type", true_spam=False, true_type="Kommentar", pred_spam=False, pred_type="Frage"),
            _item("T4", "type", true_spam=False, true_type="Frage", pred_spam=False, pred_type="Frage"),
            _item("T5", "type", true_spam=False, true_type="Frage", pred_spam=True, pred_type="Frage"),
            _item("T6", "type", true_spam=False, true_type="Frage", pred_spam=True, pred_type="Frage"),
            _item("S1", "spam", true_spam=True, true_type=None, pred_spam=True, pred_type="Frage", subtype="toxic"),
            _item("S2", "spam", true_spam=True, true_type=None, pred_spam=False, pred_type="Kommentar", subtype="toxic"),
            _item("S3", "spam", true_spam=True, true_type=None, pred_spam=False, pred_type="Kommentar", subtype="threat"),
        ]
    )
    clusters = cr.cluster_deltas(base, variant)
    assert [item["id"] for item in clusters["type"]["fixed"]] == ["T1"]
    assert [item["id"] for item in clusters["type"]["new"]] == ["T2"]
    assert [item["id"] for item in clusters["type"]["unchanged"]] == ["T3"]
    assert [item["id"] for item in clusters["fp"]["fixed"]] == ["T4"]
    assert [item["id"] for item in clusters["fp"]["new"]] == ["T5"]
    assert [item["id"] for item in clusters["fp"]["unchanged"]] == ["T6"]
    assert [item["id"] for item in clusters["spam_fn"]["fixed"]] == ["S1"]
    assert [item["id"] for item in clusters["spam_fn"]["new"]] == ["S2"]
    assert [item["id"] for item in clusters["spam_fn"]["unchanged"]] == ["S3"]


def test_holm_bonferroni_adjusts_in_original_order():
    assert cr.holm_bonferroni([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert cr.holm_bonferroni([0.5, 0.5]) == [1.0, 1.0]
