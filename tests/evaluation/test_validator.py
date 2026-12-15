"""TDD tests for the datensatz_A validator (Task 6)."""

from __future__ import annotations

import copy

from evaluation.threshold_calibration.scripts.build_dataset import build
from evaluation.threshold_calibration.scripts.validate_dataset import validate


def _build(mini_pool, mini_plan):
    return build(mini_pool, seed=42, size_plan=mini_plan)


def _errors(messages, mini_pool, mini_plan):
    report = validate(messages, mini_pool, size_plan=mini_plan)
    return report["errors"]


def test_valid_dataset_passes(mini_pool, mini_plan) -> None:
    messages = _build(mini_pool, mini_plan)
    report = validate(messages, mini_pool, size_plan=mini_plan)
    assert report["errors"] == []


def test_detects_wrong_session_size(mini_pool, mini_plan) -> None:
    messages = [m for m in _build(mini_pool, mini_plan) if m["session"] != 1]
    errors = _errors(messages, mini_pool, mini_plan)
    assert any("Größenplan" in e or "Session" in e for e in errors)


def test_detects_intra_session_duplicate(mini_pool, mini_plan) -> None:
    messages = _build(mini_pool, mini_plan)
    session_one = [m for m in messages if m["session"] == 1]
    session_one[1]["text"] = session_one[0]["text"]
    assert any("duplikat" in e.lower() for e in _errors(messages, mini_pool, mini_plan))


def test_detects_missing_nd_tag(mini_pool, mini_plan) -> None:
    messages = _build(mini_pool, mini_plan)
    for m in messages:
        if "nd_group:ND_T01_a" in m["notes"]:
            m["notes"] = m["notes"].replace("nd_group:ND_T01_a", "").strip()
            break
    assert any("ND" in e for e in _errors(messages, mini_pool, mini_plan))


def test_detects_type_mismatch(mini_pool, mini_plan) -> None:
    messages = _build(mini_pool, mini_plan)
    messages[0]["labels"]["true_type"] = "Kommentar"
    assert any("true_type" in e for e in _errors(messages, mini_pool, mini_plan))


def test_detects_emoji(mini_pool, mini_plan) -> None:
    messages = _build(mini_pool, mini_plan)
    messages[0]["text"] = messages[0]["text"] + " 😀"
    assert any("Emoji" in e for e in _errors(messages, mini_pool, mini_plan))


def test_detects_unknown_text(mini_pool, mini_plan) -> None:
    messages = _build(mini_pool, mini_plan)
    messages[0]["text"] = "ein voellig unbekannter text aus dem nichts"
    assert any("unbekannt" in e.lower() for e in _errors(messages, mini_pool, mini_plan))


def test_detects_hn_not_colocated(mini_pool, mini_plan) -> None:
    messages = _build(mini_pool, mini_plan)
    hn = [m for m in messages if "hn_pair:HN01" in m["notes"]]
    assert len(hn) == 2
    other_session = 2 if hn[0]["session"] != 2 else 3
    hn[1]["session"] = other_session
    hn[1]["id"] = f"A_s{other_session:03d}_m99"
    assert any("HN" in e for e in _errors(messages, mini_pool, mini_plan))


def test_detects_non_sequential_ids(mini_pool, mini_plan) -> None:
    messages = _build(mini_pool, mini_plan)
    messages[0]["id"] = "A_s001_m99"
    assert any("id" in e.lower() for e in _errors(messages, mini_pool, mini_plan))


def test_validator_does_not_mutate_input(mini_pool, mini_plan) -> None:
    messages = _build(mini_pool, mini_plan)
    snapshot = copy.deepcopy(messages)
    validate(messages, mini_pool, size_plan=mini_plan)
    assert messages == snapshot
