"""Greedy complete-linkage clustering tests (offline, precomputed matrices)."""

from __future__ import annotations

import numpy as np

from backend.services.clustering import greedy_cluster, greedy_cluster_by_type


def test_greedy_cluster_keeps_lecturer_example_split() -> None:
    # Measured with text-embedding-3-small on the lecturer's example: the
    # clock-time question [4] must NOT join the exam/term cluster.
    sim = np.array(
        [
            [1.000, 0.616, 0.502, 0.511, 0.378],
            [0.616, 1.000, 0.423, 0.372, 0.395],
            [0.502, 0.423, 1.000, 0.353, 0.403],
            [0.511, 0.372, 0.353, 1.000, 0.250],
            [0.378, 0.395, 0.403, 0.250, 1.000],
        ]
    )

    clusters = greedy_cluster(["0", "1", "2", "3", "4"], sim, threshold=0.30)

    assert clusters == [["0", "1", "2", "3"], ["4"]]


def test_greedy_cluster_rejects_anchor_without_all_member_links() -> None:
    # Message 2 is similar to the seed 0 (0.6) but unrelated to member 1 (0.0),
    # so the complete-linkage gate keeps it out of the {0, 1} cluster. A
    # seed-only algorithm would have admitted it via the strong 0.9 anchor.
    sim = np.array(
        [
            [1.0, 0.9, 0.6],
            [0.9, 1.0, 0.0],
            [0.6, 0.0, 1.0],
        ]
    )

    clusters = greedy_cluster(["0", "1", "2"], sim, threshold=0.5)

    assert clusters == [["0", "1"], ["2"]]


def test_greedy_cluster_picks_highest_mean_among_matching_clusters() -> None:
    # Message 2 is linked to both clusters but closer to A (mean 0.5 vs 0.45);
    # message 3 must not join A because its link to 2 is below the threshold.
    sim = np.array(
        [
            [1.0, 0.0, 0.5, 0.49],
            [0.0, 1.0, 0.45, 0.49],
            [0.5, 0.45, 1.0, 0.0],
            [0.49, 0.49, 0.0, 1.0],
        ]
    )

    clusters = greedy_cluster(["0", "1", "2", "3"], sim, threshold=0.40)

    assert clusters == [["0", "2"], ["1", "3"]]


def test_greedy_cluster_threshold_margin_is_exclusive() -> None:
    sim = np.array([[1.0, 0.3], [0.3, 1.0]])

    assert greedy_cluster(["a", "b"], sim, threshold=0.30) == [["a", "b"]]
    assert greedy_cluster(["a", "b"], sim, threshold=0.3001) == [["a"], ["b"]]


def test_greedy_cluster_empty_input() -> None:
    assert greedy_cluster([], np.empty((0, 0))) == []


def test_cluster_by_type_separates_questions_and_comments() -> None:
    # All pairwise similarities are high: without a type gate everything
    # would land in one cluster.
    sim = np.full((4, 4), 0.9)
    np.fill_diagonal(sim, 1.0)
    types = ["Frage", "Kommentar", "Frage", "Kommentar"]

    clusters = greedy_cluster_by_type(["0", "1", "2", "3"], sim, types, threshold=0.3)

    assert clusters == [["0", "2"], ["1", "3"]]


def test_cluster_by_type_works_with_interleaved_order() -> None:
    sim = np.full((4, 4), 0.9)
    np.fill_diagonal(sim, 1.0)
    types = ["Kommentar", "Frage", "Kommentar", "Frage"]

    clusters = greedy_cluster_by_type(["0", "1", "2", "3"], sim, types, threshold=0.3)

    # Fixed ordering: questions cluster first, then comments.
    assert clusters == [["1", "3"], ["0", "2"]]


def test_cluster_by_type_ignores_unclassified_messages() -> None:
    sim = np.full((3, 3), 0.9)
    np.fill_diagonal(sim, 1.0)
    types = ["Frage", "Kommentar", "Unklassifiziert"]

    clusters = greedy_cluster_by_type(["0", "1", "2"], sim, types, threshold=0.3)

    assert clusters == [["0"], ["1"]]
    assert "2" not in [mid for cluster in clusters for mid in cluster]


def test_cluster_by_type_single_type_matches_greedy() -> None:
    sim = np.array([[1.0, 0.7, 0.2], [0.7, 1.0, 0.2], [0.2, 0.2, 1.0]])

    by_type = greedy_cluster_by_type(
        ["a", "b", "c"], sim, ["Frage", "Frage", "Frage"], threshold=0.3
    )
    plain = greedy_cluster(["a", "b", "c"], sim, threshold=0.3)

    assert by_type == plain == [["a", "b"], ["c"]]


def test_cluster_by_type_empty_input() -> None:
    assert greedy_cluster_by_type([], np.empty((0, 0)), []) == []