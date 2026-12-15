"""Offline tests for the OpenAI-compatible embedding swap.

The embedding pipeline talks to the LiteLLM proxy (OpenAI-compatible), so
offline tests stub the network boundary: ``LLMClient.embed`` is faked before
any real request could be issued.
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.core.config import settings
from backend.services import vector_service
from backend.services.embedding_store import EmbeddingStore
from backend.services.llm_gateway import LLMClient


def test_embedding_dimension_reports_settings_default() -> None:
    assert settings.embedding_dimension == 3072
    assert vector_service.embedding_dimension() == settings.embedding_dimension


class _FakeLLMClient:
    """Stands in for the shared ``LLMClient``; returns canned vectors."""

    def __init__(self, vectors: list[list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return self.vectors


async def test_embed_batch_returns_float32_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    vectors = [[float(i + j) for i in range(settings.embedding_dimension)] for j in range(3)]
    monkeypatch.setattr(vector_service, "llm_client", _FakeLLMClient(vectors))

    out = await vector_service.embed_batch(["alpha", "beta", "gamma"])

    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float32
    assert out.shape == (3, settings.embedding_dimension)
    np.testing.assert_array_equal(out[1], vectors[1])


async def test_embed_batch_rejects_wrong_dimension(monkeypatch: pytest.MonkeyPatch) -> None:
    vectors = [
        [float(i + j) for i in range(settings.embedding_dimension + 1)] for j in range(2)
    ]
    monkeypatch.setattr(vector_service, "llm_client", _FakeLLMClient(vectors))

    with pytest.raises(ValueError, match="EMBEDDING_DIMENSION"):
        await vector_service.embed_batch(["alpha", "beta"])


async def test_embed_batch_allows_empty_input(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vector_service, "llm_client", _FakeLLMClient([]))

    out = await vector_service.embed_batch([])

    assert out.shape == (0,)


async def test_embed_batch_forwards_texts_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeLLMClient([[float(i)] * settings.embedding_dimension for i in range(2)])
    monkeypatch.setattr(vector_service, "llm_client", fake)

    await vector_service.embed_batch(["erster", "zweiter"])

    assert fake.calls == [["erster", "zweiter"]]


async def test_get_embedding_returns_single_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    vectors = [[float(0)] * settings.embedding_dimension]
    monkeypatch.setattr(vector_service, "llm_client", _FakeLLMClient(vectors))

    out = await vector_service.get_embedding("ein einzelner text")

    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float32
    assert out.shape == (settings.embedding_dimension,)
    np.testing.assert_array_equal(out, vectors[0])


async def test_llm_client_embed_chunks_and_keeps_order(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeEmbeddings:
        def __init__(self) -> None:
            self.received: list[list[str]] = []

        async def create(self, model: str, input: list[str]) -> object:
            self.received.append(input)
            return _FakeResponse(_FakeDatum([float(len(t)) + s for s in range(3)]) for t in input)

    class _FakeClient:
        def __init__(self) -> None:
            self.embeddings = _FakeEmbeddings()

    class _FakeDatum:
        def __init__(self, embedding: list[float]) -> None:
            self.embedding = embedding

    class _FakeResponse:
        def __init__(self, data) -> None:
            self.data = list(data)

    client = LLMClient()
    fake_client = _FakeClient()
    monkeypatch.setattr(client, "_get_client", lambda: fake_client)
    monkeypatch.setattr(settings, "embedding_batch_size", 2)

    out = await client.embed(["ab", "abc", "abcd", "abcde", "abcdef"])

    assert fake_client.embeddings.received == [["ab", "abc"], ["abcd", "abcde"], ["abcdef"]]
    assert out == [
        [2.0, 3.0, 4.0],
        [3.0, 4.0, 5.0],
        [4.0, 5.0, 6.0],
        [5.0, 6.0, 7.0],
        [6.0, 7.0, 8.0],
    ]


async def test_rebuild_from_texts_uses_async_batch_embed() -> None:
    store = EmbeddingStore(dim=4)
    pairs = [("m1", "alpha"), ("m2", "beta")]

    async def _embed(texts: list[str]) -> np.ndarray:
        return np.array([[float(len(t))] * 4 for t in texts], dtype=np.float32)

    await store.rebuild_from_texts(pairs, _embed)

    assert store.ids == ["m1", "m2"]
    assert store.similarity_matrix().shape == (2, 2)
    np.testing.assert_allclose(store.similarity_matrix()[0, 1], 1.0)


async def test_rebuild_from_texts_empty_resets_matrix() -> None:
    store = EmbeddingStore(dim=4)
    store.add("x", np.full(4, 1.0, dtype=np.float32))

    async def _embed(texts: list[str]) -> np.ndarray:
        return np.empty((0, 4), dtype=np.float32)

    await store.rebuild_from_texts([], _embed)

    assert store.ids == []
    assert store.similarity_matrix().shape == (0, 0)