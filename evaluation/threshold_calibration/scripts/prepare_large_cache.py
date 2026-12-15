"""Kopiert den 3-large-Cache aus dem Studien-Archiv nach embeddings_large/data (SHA256-verifiziert).

Quelle ist der per ``restore_embeddings`` wiederhergestellte Studien-Cache;
die Kopie wird gegen das Studien-Manifest und den Datensatz validiert, damit
der Large-Lauf (2.956 × 3072, identische IDs) beweisbar auf denselben Daten
basiert wie der Small-Lauf.

Usage:
    uv run python -m evaluation.threshold_calibration.scripts.prepare_large_cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evaluation.threshold_calibration.scripts.calib_common import (
    load_dataset,
    load_embedding_cache,
)

CAL_DIR = Path(__file__).resolve().parents[1]
SMALL_DIR = CAL_DIR / "embeddings_small"
LARGE_DIR = CAL_DIR / "embeddings_large"
STUDY_DIR = Path(__file__).resolve().parents[2] / "embedding_model_study"
STUDY_CACHE = STUDY_DIR / "data" / "embeddings" / "text-embedding-3-large.json"
STUDY_MANIFEST = STUDY_DIR / "data" / "embeddings_archiv" / "manifest.json"
SLUG = "text-embedding-3-large"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_verified(source: Path, target: Path, expected_sha256: str) -> str:
    """Kopiert ``source`` nach ``target``; ``copied`` | ``skipped``, prüft SHA256."""
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"Quelle weicht vom Manifest ab: {source}")
    if target.exists() and target.read_bytes() == data:
        return "skipped"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return "copied"


def validate_cache(
    dataset_path: Path,
    cache_path: Path,
    expected_dim: int = 3072,
    expected_model: str = "openai/text-embedding-3-large",
) -> dict:
    model, dim, ids, _matrix = load_embedding_cache(cache_path)
    messages = load_dataset(dataset_path)
    if model != expected_model:
        raise ValueError(f"Modell im Cache ist {model!r}, erwartet {expected_model!r}")
    if dim != expected_dim:
        raise ValueError(f"Dimension {dim}, erwartet {expected_dim}")
    if ids != [m["id"] for m in messages]:
        raise ValueError("Cache-IDs weichen vom Datensatz ab")
    return {"model": model, "dim": dim, "n": len(ids)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-cache", type=Path, default=STUDY_CACHE)
    parser.add_argument("--manifest", type=Path, default=STUDY_MANIFEST)
    parser.add_argument("--target-dir", type=Path, default=LARGE_DIR / "data")
    parser.add_argument("--dataset", type=Path, default=SMALL_DIR / "data" / "datensatz_A.json")
    args = parser.parse_args(argv)

    if not args.study_cache.exists():
        print("❌ Studien-Cache fehlt — erst restore_embeddings ausführen")
        return 1
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entry = manifest[SLUG]

    target = args.target_dir / "datensatz_A_embeddings.json"
    status = copy_verified(args.study_cache, target, entry["sha256"])

    for name in ("datensatz_A.json", "datensatz_A.meta.json"):
        src = args.dataset.parent / name
        copy_verified(src, args.target_dir / name, sha256_of(src))

    info = validate_cache(args.target_dir / "datensatz_A.json", target)
    print(f"✅ Cache {status}: {target} ({info['n']} × {info['dim']}, {info['model']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
