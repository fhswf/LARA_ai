from __future__ import annotations

import numpy as np

from backend.services.clustering import hac_cluster, hac_cluster_by_type


def canonical(clusters: list[list[str]]) -> list[tuple[str, ...]]:
    return sorted(tuple(sorted(cluster)) for cluster in clusters)


def test_hac_cluster_merges_mutually_similar_messages() -> None:
    sim = np.array(
        [
            [1.0, 0.6, 0.1],
            [0.6, 1.0, 0.1],
            [0.1, 0.1, 1.0],
        ]
    )

    clusters = hac_cluster(["0", "1", "2"], sim, threshold=0.5)

    assert clusters == [["0", "1"], ["2"]]


def test_hac_cluster_prefers_global_complete_linkage_over_greedy_order() -> None:
    sim = np.array(
        [
            [1.000, 0.616, 0.502, 0.511, 0.378],
            [0.616, 1.000, 0.423, 0.372, 0.395],
            [0.502, 0.423, 1.000, 0.353, 0.403],
            [0.511, 0.372, 0.353, 1.000, 0.250],
            [0.378, 0.395, 0.403, 0.250, 1.000],
        ]
    )

    clusters = hac_cluster(["0", "1", "2", "3", "4"], sim, threshold=0.30)

    assert clusters == [["0", "1", "2", "4"], ["3"]]


def test_hac_cluster_rejects_anchor_without_all_member_links() -> None:
    sim = np.array(
        [
            [1.0, 0.9, 0.6],
            [0.9, 1.0, 0.0],
            [0.6, 0.0, 1.0],
        ]
    )

    clusters = hac_cluster(["0", "1", "2"], sim, threshold=0.5)

    assert clusters == [["0", "1"], ["2"]]


def test_hac_cluster_is_order_invariant() -> None:
    sim = np.array(
        [
            [1.0, 0.9, 0.6, 0.0],
            [0.9, 1.0, 0.0, 0.0],
            [0.6, 0.0, 1.0, 0.7],
            [0.0, 0.0, 0.7, 1.0],
        ]
    )
    ids = ["0", "1", "2", "3"]
    permutation = [3, 2, 0, 1]

    original = hac_cluster(ids, sim, threshold=0.5)
    permuted = hac_cluster(
        [ids[i] for i in permutation],
        sim[np.ix_(permutation, permutation)],
        threshold=0.5,
    )

    assert canonical(original) == canonical(permuted) == [("0", "1"), ("2", "3")]


def test_hac_cluster_threshold_margin_is_inclusive() -> None:
    sim = np.array([[1.0, 0.3], [0.3, 1.0]])

    assert hac_cluster(["a", "b"], sim, threshold=0.30) == [["a", "b"]]
    assert hac_cluster(["a", "b"], sim, threshold=0.3001) == [["a"], ["b"]]


def test_hac_cluster_empty_input() -> None:
    assert hac_cluster([], np.empty((0, 0))) == []


def test_hac_cluster_by_type_separates_questions_and_comments() -> None:
    sim = np.full((4, 4), 0.9)
    np.fill_diagonal(sim, 1.0)
    types = ["Frage", "Kommentar", "Frage", "Kommentar"]

    clusters = hac_cluster_by_type(["0", "1", "2", "3"], sim, types, threshold=0.3)

    assert clusters == [["0", "2"], ["1", "3"]]


def test_hac_cluster_by_type_works_with_interleaved_order() -> None:
    sim = np.full((4, 4), 0.9)
    np.fill_diagonal(sim, 1.0)
    types = ["Kommentar", "Frage", "Kommentar", "Frage"]

    clusters = hac_cluster_by_type(["0", "1", "2", "3"], sim, types, threshold=0.3)

    assert clusters == [["1", "3"], ["0", "2"]]


def test_hac_cluster_by_type_ignores_unclassified_messages() -> None:
    sim = np.full((3, 3), 0.9)
    np.fill_diagonal(sim, 1.0)
    types = ["Frage", "Kommentar", "Unklassifiziert"]

    clusters = hac_cluster_by_type(["0", "1", "2"], sim, types, threshold=0.3)

    assert clusters == [["0"], ["1"]]
    assert "2" not in [mid for cluster in clusters for mid in cluster]


def test_hac_cluster_by_type_single_type_matches_plain_hac() -> None:
    sim = np.array([[1.0, 0.7, 0.2], [0.7, 1.0, 0.2], [0.2, 0.2, 1.0]])

    by_type = hac_cluster_by_type(
        ["a", "b", "c"], sim, ["Frage", "Frage", "Frage"], threshold=0.3
    )
    plain = hac_cluster(["a", "b", "c"], sim, threshold=0.3)

    assert by_type == plain == [["a", "b"], ["c"]]


def test_hac_cluster_by_type_empty_input() -> None:
    assert hac_cluster_by_type([], np.empty((0, 0)), []) == []
