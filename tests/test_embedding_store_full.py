"""Coverage for embedding-store registry and subset similarity views."""

from __future__ import annotations

import numpy as np

from backend.services import clustering
from backend.services.embedding_store import (
    EmbeddingStore,
    StoreRegistry,
    drop_session_store,
    get_store,
    registry,
)


def test_similarity_matrix_subset_preserves_requested_order() -> None:
    store = EmbeddingStore(dim=2)
    store.add("a", np.array([1.0, 0.0], dtype=np.float32))
    store.add("b", np.array([0.0, 1.0], dtype=np.float32))
    store.add("c", np.array([1.0, 1.0], dtype=np.float32))

    subset = store.similarity_matrix(["c", "a"])

    assert subset.shape == (2, 2)
    assert subset[1, 0] == subset[0, 1]


def test_registry_creates_reuses_and_drops_stores() -> None:
    registry = StoreRegistry()

    first = registry.get("S1", 3)
    second = registry.get("S1", 3)
    assert first is second
    assert registry.stores == {"S1": first}

    registry.drop("S1")
    assert registry.stores == {}


def test_module_level_store_helpers() -> None:
    try:
        store = get_store("helper-session", 2)
        assert registry.stores["helper-session"] is store
    finally:
        drop_session_store("helper-session")

    assert "helper-session" not in registry.stores


def test_rank_state_clusters_aggregates_votes_and_ignores_unclustered() -> None:
    state = {
        "messages": [
            {"cluster_id": 1, "upvotes": 1},
            {"cluster_id": 1, "upvotes": 2},
            {"cluster_id": 2, "upvotes": 0},
            {"cluster_id": None, "upvotes": 99},
        ],
        "clusters": [
            {"id": 1, "message_count": 2},
            {"id": 2, "message_count": 5},
        ],
    }

    clustering.rank_state_clusters(state)

    assert [cluster["id"] for cluster in state["clusters"]] == [1, 2]


def test_hac_handles_non_comparable_scores() -> None:
    clusters = clustering.hac_cluster(
        ["a", "b"], np.full((2, 2), np.nan), threshold=0.5
    )

    assert clusters == [["a"], ["b"]]


def test_cluster_by_type_rejects_unknown_algorithm() -> None:
    try:
        clustering.cluster_by_type([], np.empty((0, 0)), [], algorithm="unknown")
    except ValueError as exc:
        assert "unknown clustering algorithm" in str(exc)
    else:
        raise AssertionError("expected ValueError")
