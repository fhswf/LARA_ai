"""TDD tests for embed_and_cache (Task 8, offline with fake embedder)."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from evaluation.threshold_calibration.scripts.embed_and_cache import (
    embed_and_cache,
    require_api_key,
)


def _write_dataset(path):
    messages = [
        {"id": "A_s001_m01", "session": 1, "text": "hallo welt"},
        {"id": "A_s001_m02", "session": 1, "text": "zweite nachricht"},
    ]
    path.write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")
    return messages


def test_embed_and_cache_roundtrip(tmp_path) -> None:
    dataset = tmp_path / "ds.json"
    cache = tmp_path / "emb.json"
    _write_dataset(dataset)
    seen: dict = {}

    async def fake_embed(texts):
        seen["texts"] = list(texts)
        return np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    result = asyncio.run(
        embed_and_cache(dataset, cache, model="test-model", embed_fn=fake_embed)
    )
    assert result["status"] == "embedded"
    assert result["n"] == 2
    data = json.loads(cache.read_text(encoding="utf-8"))
    assert data["model"] == "test-model"
    assert data["dim"] == 2
    assert data["ids"] == ["A_s001_m01", "A_s001_m02"]
    assert len(data["vectors"]) == 2
    assert seen["texts"] == ["hallo welt", "zweite nachricht"]


def test_embed_and_cache_skips_valid_cache(tmp_path) -> None:
    dataset = tmp_path / "ds.json"
    cache = tmp_path / "emb.json"
    _write_dataset(dataset)

    async def fake_embed(texts):
        return np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    asyncio.run(embed_and_cache(dataset, cache, model="test-model", embed_fn=fake_embed))

    async def exploding_embed(texts):
        raise AssertionError("embed_fn darf bei gültigem Cache nicht laufen")

    result = asyncio.run(
        embed_and_cache(dataset, cache, model="test-model", embed_fn=exploding_embed)
    )
    assert result["status"] == "cached"


def test_force_reembeds(tmp_path) -> None:
    dataset = tmp_path / "ds.json"
    cache = tmp_path / "emb.json"
    _write_dataset(dataset)
    calls = {"n": 0}

    async def fake_embed(texts):
        calls["n"] += 1
        return np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    asyncio.run(embed_and_cache(dataset, cache, model="test-model", embed_fn=fake_embed))
    result = asyncio.run(
        embed_and_cache(dataset, cache, model="test-model", force=True, embed_fn=fake_embed)
    )
    assert result["status"] == "embedded"
    assert calls["n"] == 2


def test_stale_cache_is_reembedded(tmp_path) -> None:
    dataset = tmp_path / "ds.json"
    cache = tmp_path / "emb.json"
    _write_dataset(dataset)
    cache.write_text(
        json.dumps({"model": "old", "dim": 2, "ids": ["X"], "vectors": [[1.0, 0.0]]}),
        encoding="utf-8",
    )

    async def fake_embed(texts):
        return np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    result = asyncio.run(
        embed_and_cache(dataset, cache, model="test-model", embed_fn=fake_embed)
    )
    assert result["status"] == "embedded"


def test_require_api_key_raises_without_key(monkeypatch) -> None:
    from backend.core.config import settings

    monkeypatch.setattr(settings, "litellm_api_key", "")
    with pytest.raises(RuntimeError, match="LITELLM_API_KEY"):
        require_api_key()


def test_require_api_key_passes_with_key(monkeypatch) -> None:
    from backend.core.config import settings

    monkeypatch.setattr(settings, "litellm_api_key", "sk-test")
    monkeypatch.setattr(settings, "litellm_base_url", "http://localhost:4000")
    require_api_key()
