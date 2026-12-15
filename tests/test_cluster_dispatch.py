from __future__ import annotations

import numpy as np
import pytest

from backend.core.config import settings
from backend.services.clustering import cluster_by_type

IDS = ["0", "1", "2", "3", "4"]
TYPES = ["Frage"] * 5
SIM = np.array(
    [
        [1.000, 0.616, 0.502, 0.511, 0.378],
        [0.616, 1.000, 0.423, 0.372, 0.395],
        [0.502, 0.423, 1.000, 0.353, 0.403],
        [0.511, 0.372, 0.353, 1.000, 0.250],
        [0.378, 0.395, 0.403, 0.250, 1.000],
    ]
)


def test_cluster_by_type_dispatches_hac() -> None:
    clusters = cluster_by_type(IDS, SIM, TYPES, threshold=0.30, algorithm="hac")

    assert clusters == [["0", "1", "2", "4"], ["3"]]


def test_cluster_by_type_dispatches_greedy() -> None:
    clusters = cluster_by_type(IDS, SIM, TYPES, threshold=0.30, algorithm="greedy")

    assert clusters == [["0", "1", "2", "3"], ["4"]]


def test_cluster_by_type_uses_configured_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "cluster_algorithm", "hac")

    clusters = cluster_by_type(IDS, SIM, TYPES, threshold=0.30)

    assert clusters == [["0", "1", "2", "4"], ["3"]]


def test_cluster_by_type_rejects_unknown_algorithm() -> None:
    with pytest.raises(ValueError, match="algorithm"):
        cluster_by_type(IDS, SIM, TYPES, threshold=0.30, algorithm="kmeans")
