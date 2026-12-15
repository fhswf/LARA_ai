"""OpenAI-compatible embedding service.

Embeddings are produced by the LiteLLM proxy (``settings.embedding_model``)
instead of a local SBERT model. The actual API calls live on ``LLMClient``;
this module exposes the numpy-oriented wrappers the pipeline consumes.
"""

from __future__ import annotations

import numpy as np

from backend.core.config import settings
from backend.services.llm_gateway import llm_client


def embedding_dimension() -> int:
    """Return the output dimension of the configured embedding model."""
    return settings.embedding_dimension


async def embed_batch(texts: list[str]) -> np.ndarray:
    """Embed many texts into a (n, dimension) float32 matrix, order preserved."""
    vectors = await llm_client.embed(texts)
    if vectors and len(vectors[0]) != settings.embedding_dimension:
        raise ValueError(
            f"Embedding model {settings.embedding_model!r} returned "
            f"{len(vectors[0])}-dimensional vectors but EMBEDDING_DIMENSION="
            f"{settings.embedding_dimension} is configured - update "
            "EMBEDDING_DIMENSION or fix EMBEDDING_MODEL."
        )
    return np.asarray(vectors, dtype=np.float32)


async def get_embedding(text: str) -> np.ndarray:
    """Embed a single text into a 1-D float32 embedding."""
    return (await embed_batch([text]))[0]