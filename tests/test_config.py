from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.core.config import Settings


def build_settings(**overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        admin_password_hash="$2b$test",
        jwt_secret_key="test-secret",
        **overrides,
    )


def test_clustering_defaults_to_hac_and_0275(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLUSTER_ALGORITHM", raising=False)
    monkeypatch.delenv("CLUSTER_SIMILARITY_THRESHOLD", raising=False)

    settings = build_settings()

    assert settings.cluster_algorithm == "hac"
    assert settings.cluster_similarity_threshold == 0.275


def test_clustering_rejects_unknown_algorithm() -> None:
    with pytest.raises(ValidationError):
        build_settings(cluster_algorithm="kmeans")
