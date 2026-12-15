from __future__ import annotations

import numpy as np

from evaluation.pca_hac_calibration.run_pca_calibration import (
    aggregate_rows,
    build_session_data,
    fit_type_pca,
    transform_vectors,
)


def _messages() -> list[dict]:
    return [
        {
            "id": "q1",
            "session": 1,
            "labels": {"true_type": "Frage", "true_topic_id": 1},
            "notes": "",
        },
        {
            "id": "q2",
            "session": 1,
            "labels": {"true_type": "Frage", "true_topic_id": 1},
            "notes": "",
        },
        {
            "id": "q3",
            "session": 2,
            "labels": {"true_type": "Frage", "true_topic_id": 2},
            "notes": "",
        },
        {
            "id": "c1",
            "session": 1,
            "labels": {"true_type": "Kommentar", "true_topic_id": 5},
            "notes": "",
        },
        {
            "id": "c2",
            "session": 2,
            "labels": {"true_type": "Kommentar", "true_topic_id": 5},
            "notes": "",
        },
        {
            "id": "c3",
            "session": 3,
            "labels": {"true_type": "Kommentar", "true_topic_id": 6},
            "notes": "",
        },
    ]


def _vectors() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    return {
        "q1": rng.normal(size=8).astype(np.float32),
        "q2": rng.normal(size=8).astype(np.float32),
        "q3": rng.normal(size=8).astype(np.float32),
        "c1": rng.normal(size=8).astype(np.float32),
        "c2": rng.normal(size=8).astype(np.float32),
        "c3": rng.normal(size=8).astype(np.float32),
    }


def test_fit_type_pca_and_transform_vectors() -> None:
    messages = _messages()
    vectors = _vectors()
    models = fit_type_pca(messages, vectors, max_components=3)

    transformed = transform_vectors(models, messages, vectors, dimension=2)

    assert set(transformed) == {message["id"] for message in messages}
    for vector in transformed.values():
        assert vector.shape == (2,)
        assert np.isclose(np.linalg.norm(vector), 1.0)


def test_transform_vectors_rejects_unavailable_dimension() -> None:
    messages = _messages()
    vectors = _vectors()
    models = fit_type_pca(messages, vectors, max_components=1)

    try:
        transform_vectors(models, messages, vectors, dimension=2)
    except ValueError as exc:
        assert "dimension" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_build_session_data_has_similarity_and_labels() -> None:
    messages = _messages()
    vectors = _vectors()

    data = build_session_data(messages, vectors)

    assert set(data) == {1, 2, 3}
    assert data[1]["size"] == 3
    assert data[1]["types"] == ["Kommentar", "Frage", "Frage"]
    assert data[1]["topics"] == [5, 1, 1]
    assert data[1]["sim"].shape == (3, 3)
    assert np.allclose(np.diag(data[1]["sim"]), 1.0)


def test_aggregate_rows_computes_means_and_pooled_rates() -> None:
    rows = [
        {
            "size": 2,
            "band": "klein",
            "n": 2,
            "n_clusters": 1,
            "n_singletons": 0,
            "largest_share": 1.0,
            "ari": 1.0,
            "f1": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "nd_hits": 1,
            "nd_pairs": 1,
            "hn_hits": 0,
            "hn_pairs": 0,
        },
        {
            "size": 3,
            "band": "klein",
            "n": 3,
            "n_clusters": 2,
            "n_singletons": 1,
            "largest_share": 2 / 3,
            "ari": 0.5,
            "f1": 0.4,
            "precision": 0.5,
            "recall": 0.3,
            "nd_hits": 0,
            "nd_pairs": 1,
            "hn_hits": 1,
            "hn_pairs": 1,
        },
    ]

    result = aggregate_rows(rows)

    assert result["n_sessions"] == 2
    assert result["mean_ari"] == 0.75
    assert result["mean_f1"] == 0.7
    assert result["pooled_nd_recall"] == 0.5
    assert result["pooled_hn_merge_rate"] == 1.0
    assert result["mean_clusters"] == 1.5
    assert result["singleton_share"] == 1 / 6
