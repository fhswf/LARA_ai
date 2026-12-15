"""Tests for session/type embedding centering."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.session_centering.scripts.centering import (
    CenteringVariant,
    center_vectors,
    normalize_rows,
)


def _messages() -> list[dict]:
    return [
        {"id": "q1", "session": 1, "labels": {"true_type": "Frage"}},
        {"id": "q2", "session": 1, "labels": {"true_type": "Frage"}},
        {"id": "c1", "session": 1, "labels": {"true_type": "Kommentar"}},
        {"id": "c2", "session": 1, "labels": {"true_type": "Kommentar"}},
        {"id": "u1", "session": 1, "labels": {"true_type": "Unklassifiziert"}},
    ]


def _vectors() -> dict[str, np.ndarray]:
    return {
        "q1": np.array([1.0, 0.0], dtype=np.float32),
        "q2": np.array([0.0, 1.0], dtype=np.float32),
        "c1": np.array([1.0, 1.0], dtype=np.float32),
        "c2": np.array([1.0, 2.0], dtype=np.float32),
        "u1": np.array([2.0, 0.0], dtype=np.float32),
    }


def test_normalize_rows_keeps_zero_rows_zero() -> None:
    values = normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0]]))

    np.testing.assert_allclose(values[0], [0.6, 0.8])
    np.testing.assert_allclose(values[1], [0.0, 0.0])


def test_alpha_zero_matches_unit_baseline() -> None:
    result = center_vectors(
        _messages(), _vectors(), CenteringVariant("raw", "session", alpha=0.0)
    )

    expected = normalize_rows(
        np.stack([_vectors()[message["id"]] for message in _messages()])
    )
    for message, vector in zip(_messages(), expected, strict=True):
        np.testing.assert_allclose(result[message["id"]], vector)


def test_session_centering_uses_one_mean_for_all_types() -> None:
    result = center_vectors(
        _messages(),
        _vectors(),
        CenteringVariant("session", "session", alpha=1.0, min_group=2),
    )

    # Same session mean is used for q1 and c1; only their residuals differ.
    assert result["q1"].shape == (2,)
    assert not np.allclose(result["q1"], result["q2"])


def test_type_centering_uses_separate_means() -> None:
    session_result = center_vectors(
        _messages(),
        _vectors(),
        CenteringVariant("session", "session", alpha=1.0, min_group=2),
    )
    type_result = center_vectors(
        _messages(),
        _vectors(),
        CenteringVariant("type", "type", alpha=1.0, min_group=2),
    )

    assert not np.allclose(session_result["q1"], type_result["q1"])
    assert not np.allclose(session_result["c1"], type_result["c1"])


def test_small_groups_and_non_cluster_types_fall_back() -> None:
    result = center_vectors(
        [{"id": "q1", "session": 1, "labels": {"true_type": "Frage"}}],
        {"q1": np.array([3.0, 4.0], dtype=np.float32)},
        CenteringVariant("type", "type", alpha=1.0, min_group=4),
    )
    np.testing.assert_allclose(result["q1"], [0.6, 0.8])

    result = center_vectors(
        _messages(),
        _vectors(),
        CenteringVariant("type", "type", alpha=1.0, min_group=2),
    )
    np.testing.assert_allclose(result["u1"], [1.0, 0.0])


def test_zero_residual_falls_back_to_unit_vector() -> None:
    messages = [
        {"id": "a", "session": 1, "labels": {"true_type": "Frage"}},
        {"id": "b", "session": 1, "labels": {"true_type": "Frage"}},
    ]
    vectors = {
        "a": np.array([1.0, 2.0], dtype=np.float32),
        "b": np.array([1.0, 2.0], dtype=np.float32),
    }

    result = center_vectors(
        messages,
        vectors,
        CenteringVariant("type", "type", alpha=1.0, min_group=2),
    )

    np.testing.assert_allclose(result["a"], result["b"])
    assert not np.isnan(result["a"]).any()


def test_partial_centering_is_between_raw_and_full() -> None:
    raw = center_vectors(
        _messages(), _vectors(), CenteringVariant("raw", "type", alpha=0.0)
    )
    half = center_vectors(
        _messages(),
        _vectors(),
        CenteringVariant("half", "type", alpha=0.5, min_group=2),
    )
    full = center_vectors(
        _messages(),
        _vectors(),
        CenteringVariant("full", "type", alpha=1.0, min_group=2),
    )

    assert not np.allclose(raw["q1"], half["q1"])
    assert not np.allclose(half["q1"], full["q1"])


def test_variant_validates_parameters() -> None:
    with pytest.raises(ValueError):
        CenteringVariant("bad", "session", alpha=-0.1)
    with pytest.raises(ValueError):
        CenteringVariant("bad", "session", min_group=0)
    with pytest.raises(ValueError):
        CenteringVariant("bad", "unknown")
