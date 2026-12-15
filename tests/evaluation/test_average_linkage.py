"""Offline tests for evaluation-only average linkage."""

from __future__ import annotations

import numpy as np

from backend.services.clustering import hac_cluster_by_type
from evaluation.linkage_comparison.scripts.average_linkage import (
    average_linkage_by_type,
    average_linkage_cluster,
)


def _canonical(clusters: list[list[str]]) -> list[tuple[str, ...]]:
    return sorted(tuple(sorted(cluster)) for cluster in clusters)


def test_average_linkage_differs_from_complete_linkage() -> None:
    ids = ["a", "b", "c"]
    sim = np.array(
        [
            [1.0, 0.9, 0.9],
            [0.9, 1.0, 0.3],
            [0.9, 0.3, 1.0],
        ]
    )

    average = average_linkage_cluster(ids, sim, threshold=0.5)
    complete = hac_cluster_by_type(ids, sim, ["Frage"] * 3, threshold=0.5)

    assert average == [["a", "b", "c"]]
    assert _canonical(complete) == [("a", "b"), ("c",)]


def test_average_linkage_update_uses_cluster_sizes() -> None:
    ids = ["a", "b", "c", "d"]
    sim = np.array(
        [
            [1.0, 0.9, 0.9, 0.3],
            [0.9, 1.0, 0.9, 0.3],
            [0.9, 0.9, 1.0, 0.9],
            [0.3, 0.3, 0.9, 1.0],
        ]
    )

    result = average_linkage_cluster(ids, sim, threshold=0.5)

    assert _canonical(result) == [("a", "b", "c", "d")]


def test_average_linkage_threshold_is_inclusive() -> None:
    sim = np.array([[1.0, 0.3], [0.3, 1.0]])

    assert average_linkage_cluster(["a", "b"], sim, 0.3) == [["a", "b"]]
    assert average_linkage_cluster(["a", "b"], sim, 0.3001) == [["a"], ["b"]]


def test_average_linkage_handles_ties_and_permutations() -> None:
    ids = ["0", "1", "2", "3"]
    sim = np.full((4, 4), 0.5)
    np.fill_diagonal(sim, 1.0)

    original = average_linkage_cluster(ids, sim, 0.5)
    permutation = [2, 0, 3, 1]
    permuted_ids = [ids[index] for index in permutation]
    permuted = average_linkage_cluster(
        permuted_ids, sim[np.ix_(permutation, permutation)], 0.5
    )

    assert _canonical(original) == _canonical(permuted) == [("0", "1", "2", "3")]


def test_average_linkage_empty_and_single() -> None:
    assert average_linkage_cluster([], np.empty((0, 0)), 0.5) == []
    assert average_linkage_cluster(["a"], np.ones((1, 1)), 0.5) == [["a"]]


def test_average_linkage_by_type_separates_questions_and_comments() -> None:
    sim = np.full((4, 4), 0.9)
    np.fill_diagonal(sim, 1.0)
    types = ["Frage", "Kommentar", "Frage", "Kommentar"]

    result = average_linkage_by_type(
        ["0", "1", "2", "3"], sim, types, threshold=0.5
    )

    assert _canonical(result) == [("0", "2"), ("1", "3")]


def test_average_linkage_by_type_ignores_unclassified() -> None:
    sim = np.full((3, 3), 0.9)
    np.fill_diagonal(sim, 1.0)
    types = ["Frage", "Kommentar", "Unklassifiziert"]

    result = average_linkage_by_type(["0", "1", "2"], sim, types, threshold=0.5)

    assert _canonical(result) == [("0",), ("1",)]
