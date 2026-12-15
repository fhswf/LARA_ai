"""In-memory embedding store for semantic clustering.

Holds session embeddings in memory.
Concurrency: The batch scheduler is the sole writer.
Recovery: Recomputed from SQLite texts on restart instead of persistent serialization.
"""

from __future__ import annotations

import numpy as np


class EmbeddingStore:
    """Holds session embeddings in memory for one session.

    Concurrency: the batch scheduler is the sole writer to an instance's
    matrix; the HTTP layer may only pop whole sessions from the registry.
    """

    def __init__(self, dim: int):
        self._ids: list[str] = []
        self._matrix: np.ndarray = np.empty((0, dim), dtype=np.float32)

    @property
    def ids(self) -> list[str]:
        """Message ids in matrix row order (read-only view)."""
        return self._ids

    def add(self, message_id: str, vector: np.ndarray) -> None:
        self._ids.append(str(message_id))
        self._matrix = np.vstack([self._matrix, vector])

    def similarity_matrix(self, ids: list[str] | None = None) -> np.ndarray:
        normed = self._matrix / np.linalg.norm(self._matrix, axis=1, keepdims=True)
        full = normed @ normed.T
        if ids is None:
            return full
        pos = {i: p for p, i in enumerate(self._ids)}
        idx = [pos[i] for i in ids]
        return full[np.ix_(idx, idx)]

    async def rebuild_from_texts(
        self,
        id_text_pairs: list[tuple[str, str]],
        embed_batch,
    ) -> None:
        """(Re)build the store from persisted texts using a batched embedder.

        ``embed_batch`` is an async callable mapping a list of texts to a
        (n, dimension) array, keeping the input order. The API-backed
        embedder makes the old thread-offload unnecessary: recovery is fully
        async on the event loop.
        """
        self._ids = [str(msg_id) for msg_id, _ in id_text_pairs]
        if not id_text_pairs:
            self._matrix = np.empty((0, self._matrix.shape[1]), dtype=np.float32)
            return
        vectors = await embed_batch([text for _, text in id_text_pairs])
        self._matrix = np.asarray(vectors, dtype=np.float32)


class StoreRegistry:
    """Registry of per-session embedding stores.

    Concurrency: the batch scheduler is the ONLY writer to the matrices;
    the HTTP layer may only pop whole sessions from this registry.
    """

    def __init__(self) -> None:
        self._stores: dict[str, EmbeddingStore] = {}

    @property
    def stores(self) -> dict[str, EmbeddingStore]:
        """Read-only view of the registry."""
        return self._stores

    def get(self, session_id: str, dim: int) -> EmbeddingStore:
        """Return the session's store, creating it on first use with the given dimension."""
        store = self._stores.get(session_id)
        if store is None:
            store = EmbeddingStore(dim=dim)
            self._stores[session_id] = store
        return store

    def drop(self, session_id: str) -> None:
        """Atomically remove a session's store from the registry (dict pop only)."""
        self._stores.pop(session_id, None)


registry = StoreRegistry()


def get_store(session_id: str, dim: int) -> EmbeddingStore:
    """Return the session's store, creating it on first use with the given dimension."""
    return registry.get(session_id, dim)


def drop_session_store(session_id: str) -> None:
    """Atomically remove a session's store from the registry (dict pop only)."""
    registry.drop(session_id)