"""Score-rank tests for cluster prioritisation (F10 weighted scoring)."""

from __future__ import annotations

from backend.services.clustering import cluster_score, rank_clusters


def test_cluster_score_sums_weighted_parts() -> None:
    assert cluster_score(message_count=3, upvotes=0) == 3.0
    assert cluster_score(message_count=1, upvotes=1) == 3.0
    assert cluster_score(message_count=0, upvotes=2) == 4.0


def test_rank_clusters_orders_by_score_descending() -> None:
    clusters = [
        {"id": 1, "message_count": 5},
        {"id": 2, "message_count": 1},
        {"id": 3, "message_count": 2},
    ]
    # Scores: 5, 1 + 2*3 = 7, 2 + 2*1 = 4 → a small cluster with votes ranks first.
    upvotes = {2: 3, 3: 1}

    ranked = rank_clusters(clusters, upvotes)

    assert [cluster["id"] for cluster in ranked] == [2, 1, 3]


def test_rank_clusters_without_votes_ranks_by_message_count() -> None:
    clusters = [
        {"id": 1, "message_count": 2},
        {"id": 2, "message_count": 9},
    ]

    ranked = rank_clusters(clusters, {})

    assert [cluster["id"] for cluster in ranked] == [2, 1]