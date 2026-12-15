"""Evaluation-only agglomerative average linkage (UPGMA)."""

from __future__ import annotations

import numpy as np

CLUSTER_TYPES = ("Frage", "Kommentar")


def average_linkage_cluster(
    ids: list[str],
    similarity_matrix: np.ndarray,
    threshold: float,
) -> list[list[str]]:
    """Cluster with average linkage and a complete-similarity threshold.

    The merge choice and tie-breaking mirror the production HAC style:
    global best pair first, ties resolved by sorted message IDs. The
    cross-cluster similarity is the weighted mean over all cross pairs:

        sim(A, B) = sum(sim(a, b)) / (|A| * |B|)

    After merging A and B:

        sim(C, A∪B) = (|A| * sim(C,A) + |B| * sim(C,B)) / (|A| + |B|)
    """
    if not ids:
        return []

    cluster_sim = np.array(similarity_matrix, dtype=float, copy=True)
    clusters: list[list[int]] = [[index] for index in range(len(ids))]
    cluster_keys: list[tuple[str, ...]] = [(ids[index],) for index in range(len(ids))]
    sizes = [1] * len(ids)
    active = np.ones(len(ids), dtype=bool)

    while int(active.sum()) > 1:
        active_indices = np.flatnonzero(active)
        scores = np.triu(
            cluster_sim[np.ix_(active_indices, active_indices)], k=1
        )
        best_score = float(scores.max())
        if best_score < threshold:
            break

        tie_rows, tie_cols = np.where(np.triu(scores == best_score, k=1))
        best_pair: tuple[int, int] | None = None
        best_key: tuple[tuple[str, ...], tuple[str, ...]] | None = None
        for row, col in zip(tie_rows.tolist(), tie_cols.tolist(), strict=True):
            left = int(active_indices[row])
            right = int(active_indices[col])
            left_key = cluster_keys[left]
            right_key = cluster_keys[right]
            key = (
                (left_key, right_key)
                if left_key <= right_key
                else (right_key, left_key)
            )
            if best_key is None or key < best_key:
                best_key = key
                best_pair = (left, right)

        if best_pair is None:
            break

        left, right = best_pair
        left_size = sizes[left]
        right_size = sizes[right]
        clusters[left].extend(clusters[right])
        clusters[left].sort()
        cluster_keys[left] = tuple(sorted(ids[index] for index in clusters[left]))
        sizes[left] = left_size + right_size
        cluster_sim[left, :] = (
            left_size * cluster_sim[left, :] + right_size * cluster_sim[right, :]
        ) / sizes[left]
        cluster_sim[:, left] = cluster_sim[left, :]
        cluster_sim[left, left] = 1.0
        active[right] = False

    active_indices = np.flatnonzero(active)
    active_clusters = [clusters[int(index)] for index in active_indices]
    active_clusters.sort(key=lambda members: members[0])
    return [[ids[index] for index in cluster] for cluster in active_clusters]


def average_linkage_by_type(
    ids: list[str],
    similarity_matrix: np.ndarray,
    types: list[str],
    threshold: float,
) -> list[list[str]]:
    """Cluster questions and comments separately with average linkage."""
    clusters: list[list[str]] = []
    for message_type in CLUSTER_TYPES:
        members = [index for index, value in enumerate(types) if value == message_type]
        if not members:
            continue
        sub_ids = [ids[index] for index in members]
        sub_matrix = similarity_matrix[np.ix_(members, members)]
        clusters.extend(average_linkage_cluster(sub_ids, sub_matrix, threshold))
    return clusters
