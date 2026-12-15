"""Unit tests for calib_common metric helpers (hand-computed examples)."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.threshold_calibration.scripts import calib_common as cc

# ---------------------------------------------------------------- grid


def test_threshold_grid_shape_and_bounds() -> None:
    grid = cc.THRESHOLD_GRID
    assert len(grid) == 101
    assert grid[0] == 0.15
    assert grid[-1] == 0.65
    assert all(round(t, 4) == t for t in grid)
    assert grid[1] == 0.155


# ------------------------------------------------- similarity / clustering


def test_similarity_matrix_cosine_known_values() -> None:
    vecs = np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    sim = cc.similarity_matrix(vecs)
    assert sim.shape == (3, 3)
    np.testing.assert_allclose(sim[0, 1], 0.0, atol=1e-6)
    np.testing.assert_allclose(sim[0, 2], 1 / np.sqrt(2), atol=1e-6)
    np.testing.assert_allclose(np.diag(sim), 1.0, atol=1e-6)


def test_cluster_session_complete_linkage_gate() -> None:
    ids = ["a", "b", "c"]
    types = ["Frage", "Frage", "Frage"]
    sim = np.asarray(
        [[1.0, 0.9, 0.2], [0.9, 1.0, 0.2], [0.2, 0.2, 1.0]], dtype=np.float32
    )
    cluster_of = cc.cluster_session(ids, sim, types, threshold=0.5)
    assert cluster_of["a"] == cluster_of["b"]
    assert cluster_of["c"] != cluster_of["a"]


def test_cluster_session_separates_types() -> None:
    ids = ["a", "b"]
    types = ["Frage", "Kommentar"]
    sim = np.asarray([[1.0, 0.95], [0.95, 1.0]], dtype=np.float32)
    cluster_of = cc.cluster_session(ids, sim, types, threshold=0.5)
    assert cluster_of["a"] != cluster_of["b"]


def test_cluster_session_hac_selects_global_merge() -> None:
    ids = ["0", "1", "2", "3", "4"]
    types = ["Frage"] * 5
    sim = np.asarray(
        [
            [1.000, 0.616, 0.502, 0.511, 0.378],
            [0.616, 1.000, 0.423, 0.372, 0.395],
            [0.502, 0.423, 1.000, 0.353, 0.403],
            [0.511, 0.372, 0.353, 1.000, 0.250],
            [0.378, 0.395, 0.403, 0.250, 1.000],
        ],
        dtype=np.float32,
    )

    greedy = cc.cluster_session(ids, sim, types, threshold=0.30, algorithm="greedy")
    hac = cc.cluster_session(ids, sim, types, threshold=0.30, algorithm="hac")

    assert greedy["4"] != greedy["0"]
    assert hac["4"] == hac["0"]
    assert hac["3"] != hac["0"]


def test_cluster_session_rejects_unknown_algorithm() -> None:
    with pytest.raises(ValueError, match="algorithm"):
        cc.cluster_session(
            ["a", "b"],
            np.asarray([[1.0, 0.9], [0.9, 1.0]], dtype=np.float32),
            ["Frage", "Frage"],
            threshold=0.5,
            algorithm="unknown",
        )


# --------------------------------------------------------- pairwise metrics


def test_pairwise_metrics_perfect_partition() -> None:
    ids = ["a", "b", "c", "d"]
    topics = [1, 1, 2, 2]
    types = ["Frage"] * 4
    cluster_of = {"a": 0, "b": 0, "c": 1, "d": 1}
    m = cc.pairwise_metrics(ids, topics, types, cluster_of)
    assert m["tp"] == 2 and m["fp"] == 0 and m["fn"] == 0
    assert m["precision"] == 1.0 and m["recall"] == 1.0 and m["f1"] == 1.0


def test_pairwise_metrics_full_merge() -> None:
    ids = ["a", "b", "c", "d"]
    topics = [1, 1, 2, 2]
    types = ["Frage"] * 4
    cluster_of = {"a": 0, "b": 0, "c": 0, "d": 0}
    m = cc.pairwise_metrics(ids, topics, types, cluster_of)
    assert m["tp"] == 2 and m["fp"] == 4 and m["fn"] == 0
    assert m["precision"] == pytest.approx(1 / 3)
    assert m["recall"] == 1.0
    assert m["f1"] == pytest.approx(0.5)


def test_pairwise_metrics_excludes_cross_type_pairs() -> None:
    ids = ["a", "b"]
    topics = [1, 1]
    types = ["Frage", "Kommentar"]
    cluster_of = {"a": 0, "b": 1}
    m = cc.pairwise_metrics(ids, topics, types, cluster_of)
    assert m["tp"] == 0 and m["fp"] == 0 and m["fn"] == 0


# -------------------------------------------------------------- cluster


def test_cluster_metrics_identical_partition_is_one() -> None:
    topics = [1, 1, 2, 2]
    pred = [0, 0, 1, 1]
    m = cc.cluster_metrics(topics, pred)
    assert m["ari"] == pytest.approx(1.0)
    assert m["nmi"] == pytest.approx(1.0)
    assert m["ami"] == pytest.approx(1.0)


# ------------------------------------------------------------------ ND/HN


def test_nd_group_recall_partial() -> None:
    cluster_of = {"a": 0, "b": 0, "c": 1}
    recall = cc.nd_group_recall({"ND1": ["a", "b", "c"]}, cluster_of)
    assert recall == pytest.approx(1 / 3)


def test_nd_group_recall_none_without_groups() -> None:
    assert cc.nd_group_recall({}, {}) is None


def test_hn_merge_rate_partial() -> None:
    cluster_of = {"a": 0, "x": 0, "b": 1, "y": 2}
    rate = cc.hn_merge_rate({"HN1": ["a", "x"], "HN2": ["b", "y"]}, cluster_of)
    assert rate == pytest.approx(0.5)


# ---------------------------------------------------------------- plateau


def test_plateau_center() -> None:
    thresholds = [0.30, 0.31, 0.32, 0.33, 0.34]
    values = [0.5, 0.6, 0.65, 0.64, 0.2]
    p = cc.plateau_center(thresholds, values, eps=0.02)
    assert p["peak_threshold"] == 0.32
    assert p["start"] == 0.32
    assert p["end"] == 0.33
    assert p["mid"] == pytest.approx(0.325)
    assert p["n"] == 2


# ------------------------------------------------------------- helpers


def test_tag_groups_parses_notes() -> None:
    messages = [
        {"id": "m1", "notes": "nd_group:ND_T08_a"},
        {"id": "m2", "notes": "nd_group:ND_T08_a hn_pair:HN03"},
        {"id": "m3", "notes": ""},
    ]
    nd = cc.tag_groups(messages, "nd_group:")
    hn = cc.tag_groups(messages, "hn_pair:")
    assert nd == {"ND_T08_a": ["m1", "m2"]}
    assert hn == {"HN03": ["m2"]}


def test_align_vectors_reorders_and_fails_on_missing() -> None:
    cache_ids = ["b", "a"]
    matrix = np.asarray([[2.0], [1.0]], dtype=np.float32)
    out = cc.align_vectors(["a", "b"], cache_ids, matrix)
    np.testing.assert_array_equal(out[:, 0], [1.0, 2.0])
    with pytest.raises(KeyError):
        cc.align_vectors(["c"], cache_ids, matrix)
