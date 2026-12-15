"""Complete-linkage clustering with greedy and HAC implementations (NumPy only).

IDs are regenerated from scratch on every batch (MVP: full re-clustering
without centroid alignment). The similarity threshold and ranking weights
are configurable via environment variables (12-Factor App).
"""

import numpy as np

from backend.core.config import settings

# Weighted prioritisation weights: one message counts 1.0, one upvote 2.0.
WEIGHT_MSG = settings.cluster_weight_msg
WEIGHT_VOTE = settings.cluster_weight_vote


def cluster_score(message_count: int, upvotes: int) -> float:
    """Weighted score for a cluster: WEIGHT_MSG * count + WEIGHT_VOTE * upvotes."""
    return WEIGHT_MSG * int(message_count) + WEIGHT_VOTE * int(upvotes)


def rank_clusters(clusters: list[dict], upvotes_by_cluster: dict[int, int]) -> list[dict]:
    """Sort clusters by weighted score descending (stable: ties keep input order)."""
    clusters.sort(
        key=lambda cluster: cluster_score(
            cluster.get("message_count", 0),
            upvotes_by_cluster.get(int(cluster["id"]), 0),
        ),
        reverse=True,
    )
    return clusters


def rank_state_clusters(state: dict) -> None:
    """Order a dashboard snapshot's clusters by the weighted score (F10), in place.

    Each cluster's upvotes are aggregated from its member messages, then the
    clusters are sorted descending by score. Used by the batch scheduler before
    broadcasting and by the SSE generator for the initial snapshot.
    """
    upvotes_by_cluster: dict[int, int] = {}
    for msg in state.get("messages", []):
        cluster_id = msg.get("cluster_id")
        if cluster_id is not None:
            upvotes_by_cluster[cluster_id] = (
                upvotes_by_cluster.get(cluster_id, 0) + int(msg.get("upvotes") or 0)
            )
    rank_clusters(state.get("clusters", []), upvotes_by_cluster)


def greedy_cluster(
    ids: list[str],
    similarity_matrix: np.ndarray,
    threshold: float = settings.cluster_similarity_threshold,
) -> list[list[str]]:
    """Group message ids greedily under a complete-linkage criterion.

    Each message (in array order) either joins the best-matching existing
    cluster or seeds a new one. Membership requires the similarity to ALL
    members of a cluster to be >= threshold (complete-linkage / furthest
    neighbour constraint, i.e. every cluster stays a clique of the threshold
    graph); among the clusters that pass this gate, the one with the highest
    mean similarity wins. This prevents strong anchors from pulling weakly
    linked messages into a cluster.

    The threshold is read from ``settings.cluster_similarity_threshold`` on
    every call unless an explicit value is passed, so configuration changes
    take effect without a restart. Returns a list of clusters, each a list
    of message ids.
    """
    clusters: list[list[int]] = []
    for i in range(len(ids)):
        best_j = -1
        best_mean = 0.0
        for j, membership in enumerate(clusters):
            min_sim = float(np.min(similarity_matrix[i, membership]))
            if min_sim < threshold:
                continue
            mean_sim = float(np.mean(similarity_matrix[i, membership]))
            if mean_sim > best_mean:
                best_mean = mean_sim
                best_j = j
        if best_j >= 0:
            clusters[best_j].append(i)
        else:
            clusters.append([i])

    return [[ids[i] for i in cluster] for cluster in clusters]


def hac_cluster(
    ids: list[str],
    similarity_matrix: np.ndarray,
    threshold: float = settings.cluster_similarity_threshold,
) -> list[list[str]]:
    """Group message ids agglomeratively under complete linkage.

    Every message starts in its own cluster. Repeatedly merge the pair of
    clusters whose worst cross-cluster similarity (the complete-linkage
    similarity) is highest, as long as that similarity is >= threshold.
    The global merge choice removes the input-order dependence of the greedy
    implementation. Ties are resolved by message ids so permutations of the
    input produce the same partition.
    """
    if not ids:
        return []

    cluster_sim = np.array(similarity_matrix, dtype=float, copy=True)
    clusters: list[list[int]] = [[i] for i in range(len(ids))]
    cluster_keys: list[tuple[str, ...]] = [(ids[i],) for i in range(len(ids))]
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
        clusters[left].extend(clusters[right])
        clusters[left].sort()
        cluster_keys[left] = tuple(sorted(ids[i] for i in clusters[left]))
        cluster_sim[left, :] = np.minimum(
            cluster_sim[left, :], cluster_sim[right, :]
        )
        cluster_sim[:, left] = cluster_sim[left, :]
        cluster_sim[left, left] = 1.0
        active[right] = False

    active_indices = np.flatnonzero(active)
    active_clusters = [clusters[int(i)] for i in active_indices]
    active_clusters.sort(key=lambda members: members[0])
    return [[ids[i] for i in members] for members in active_clusters]


def hac_cluster_by_type(
    ids: list[str],
    similarity_matrix: np.ndarray,
    types: list[str],
    threshold: float | None = None,
) -> list[list[str]]:
    """Cluster messages per type with HAC complete linkage.

    Only "Frage" and "Kommentar" are clustered; other types are excluded.
    Each type is clustered in isolation, so clusters never mix types.
    """
    if threshold is None:
        threshold = settings.cluster_similarity_threshold

    clusters: list[list[str]] = []
    for msg_type in ("Frage", "Kommentar"):
        members = [i for i, t in enumerate(types) if t == msg_type]
        if not members:
            continue
        sub_ids = [ids[i] for i in members]
        sub_matrix = similarity_matrix[np.ix_(members, members)]
        clusters.extend(hac_cluster(sub_ids, sub_matrix, threshold))
    return clusters


def greedy_cluster_by_type(
    ids: list[str],
    similarity_matrix: np.ndarray,
    types: list[str],
    threshold: float | None = None,
) -> list[list[str]]:
    """Cluster messages per type so no cluster mixes Fragen and Kommentare.

    Only the types "Frage" and "Kommentar" are clustered; any other type
    (e.g. "Unklassifiziert") is excluded entirely. Each type is clustered in
    isolation on its sub-matrix via :func:`greedy_cluster`, so clusters never
    combine messages of different types. Returns the concatenated clusters of
    all clustered types.
    """
    if threshold is None:
        threshold = settings.cluster_similarity_threshold

    clusters: list[list[str]] = []
    for msg_type in ("Frage", "Kommentar"):
        members = [i for i, t in enumerate(types) if t == msg_type]
        if not members:
            continue
        sub_ids = [ids[i] for i in members]
        sub_matrix = similarity_matrix[np.ix_(members, members)]
        clusters.extend(greedy_cluster(sub_ids, sub_matrix, threshold))
    return clusters


def cluster_by_type(
    ids: list[str],
    similarity_matrix: np.ndarray,
    types: list[str],
    threshold: float | None = None,
    algorithm: str | None = None,
) -> list[list[str]]:
    """Cluster per type with the configured complete-linkage algorithm.

    ``algorithm`` defaults to ``settings.cluster_algorithm``; ``threshold``
    defaults to ``settings.cluster_similarity_threshold``. Unknown algorithms
    fail explicitly so a bad deployment configuration cannot silently fall
    back to a different clustering behaviour.
    """
    if algorithm is None:
        algorithm = settings.cluster_algorithm

    if algorithm == "hac":
        return hac_cluster_by_type(ids, similarity_matrix, types, threshold)
    if algorithm == "greedy":
        return greedy_cluster_by_type(ids, similarity_matrix, types, threshold)
    raise ValueError(f"unknown clustering algorithm: {algorithm!r}")