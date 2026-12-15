#!/usr/bin/env python3
"""Embedding-Cache für datensatz_A.

Ruft ``vector_service.embed_batch`` (LiteLLM-Proxy) auf und speichert den
Cache im Referenzformat ``{"model", "dim", "ids", "vectors"}``. Bricht mit
klarer Meldung ab, wenn API-Key/Proxy fehlen.

Usage:
    uv run python -m evaluation.threshold_calibration.scripts.embed_and_cache [--force]
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import numpy as np

from evaluation.threshold_calibration.scripts.calib_common import (
    load_dataset,
    load_embedding_cache,
    save_embedding_cache,
)

CAL_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = CAL_DIR / "embeddings_small" / "data"
DATASET_PATH = DATA_DIR / "datensatz_A.json"
CACHE_PATH = DATA_DIR / "datensatz_A_embeddings.json"


def require_api_key() -> None:
    """Fail fast with a clear message when the proxy credentials are missing."""
    from backend.core.config import settings

    if not settings.litellm_api_key or not settings.litellm_base_url:
        raise RuntimeError(
            "LITELLM_API_KEY and LITELLM_BASE_URL must be set in the environment"
        )


def default_model() -> str:
    from backend.core.config import settings

    return settings.embedding_model


async def embed_and_cache(
    dataset_path: Path,
    cache_path: Path,
    model: str | None = None,
    force: bool = False,
    embed_fn=None,
) -> dict:
    """Embed all dataset texts and write the cache (skip when cache is valid)."""
    messages = load_dataset(dataset_path)
    ids = [m["id"] for m in messages]
    texts = [m["text"] for m in messages]

    if not force and Path(cache_path).exists():
        try:
            cached_model, _, cache_ids, matrix = load_embedding_cache(cache_path)
        except (OSError, ValueError, KeyError):
            pass
        else:
            if (
                matrix.shape[0] == len(ids)
                and cache_ids == ids
                and (model is None or cached_model == model)
            ):
                return {"status": "cached", "n": len(ids), "dim": int(matrix.shape[1])}

    if model is None:
        model = default_model()
    if embed_fn is None:
        require_api_key()
        from backend.services.vector_service import embed_batch

        embed_fn = embed_batch

    vectors = np.asarray(await embed_fn(texts), dtype=np.float32)
    if vectors.shape[0] != len(ids):
        raise ValueError(
            f"embed_fn lieferte {vectors.shape[0]} Vektoren für {len(ids)} Texte"
        )
    save_embedding_cache(cache_path, model, vectors.shape[1], ids, vectors)
    return {"status": "embedded", "n": len(ids), "dim": int(vectors.shape[1])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Cache neu berechnen")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args(argv)

    dataset = args.dataset or DATASET_PATH
    cache = args.cache or CACHE_PATH
    if not Path(dataset).exists():
        print(f"❌ {dataset} existiert nicht")
        return 1
    try:
        result = asyncio.run(embed_and_cache(dataset, cache, force=args.force))
    except RuntimeError as exc:
        print(f"❌ {exc}")
        return 1
    marker = "✅" if result["status"] == "embedded" else "⏭"
    print(
        f"{marker} {Path(dataset).name}: {result['status']} "
        f"({result['n']} Texte, dim {result['dim']}) → {cache}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
