from __future__ import annotations

import numpy as np

from evaluation.type_threshold_calibration.run_type_threshold_calibration import (
    cluster_with_type_thresholds,
    score_session_type_thresholds,
)


def test_cluster_with_type_thresholds_uses_separate_thresholds() -> None:
    sim = np.array(
        [
            [1.0, 0.6, 0.0, 0.0],
            [0.6, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.6],
            [0.0, 0.0, 0.6, 1.0],
        ]
    )
    types = ["Frage", "Frage", "Kommentar", "Kommentar"]

    cluster_of = cluster_with_type_thresholds(
        ["q1", "q2", "c1", "c2"],
        sim,
        types,
        {"Frage": 0.5, "Kommentar": 0.7},
    )

    assert cluster_of["q1"] == cluster_of["q2"]
    assert cluster_of["c1"] != cluster_of["c2"]
    assert len(set(cluster_of.values())) == 3


def test_score_session_type_thresholds_reports_per_type_metrics() -> None:
    sim = np.array(
        [
            [1.0, 0.6, 0.0, 0.0],
            [0.6, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.6],
            [0.0, 0.0, 0.6, 1.0],
        ]
    )
    session_data = {
        "ids": ["q1", "q2", "c1", "c2"],
        "size": 4,
        "band": "klein",
        "types": ["Frage", "Frage", "Kommentar", "Kommentar"],
        "topics": [1, 1, 2, 2],
        "sim": sim,
        "nd_groups": {},
        "hn_groups": {},
    }

    row = score_session_type_thresholds(
        session_data,
        {"Frage": 0.5, "Kommentar": 0.7},
    )

    assert row["ari"] == 0.5714285714285714
    assert row["frage_ari"] == 1.0
    assert row["kommentar_ari"] == 0.0
    assert row["frage_n_clusters"] == 1
    assert row["kommentar_n_clusters"] == 2
    assert row["n_clusters"] == 3


def test_score_session_type_thresholds_handles_missing_type() -> None:
    sim = np.array([[1.0, 0.6], [0.6, 1.0]])
    session_data = {
        "ids": ["q1", "q2"],
        "size": 2,
        "band": "klein",
        "types": ["Frage", "Frage"],
        "topics": [1, 1],
        "sim": sim,
        "nd_groups": {},
        "hn_groups": {},
    }

    row = score_session_type_thresholds(
        session_data,
        {"Frage": 0.5, "Kommentar": 0.7},
    )

    assert row["frage_ari"] == 1.0
    assert row["kommentar_ari"] is None
    assert row["kommentar_n_clusters"] == 0
