"""Gemeinsame Konstanten und Pfade für die Embedding-Modellstudie."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = STUDY_DIR.parents[1]
EMBED_DIR = STUDY_DIR / "data" / "embeddings"
RESULTS_DIR = STUDY_DIR / "results"

CALIBRATION_DIR = REPO_ROOT / "evaluation" / "threshold_calibration"
SMALL_DIR = CALIBRATION_DIR / "embeddings_small"
CALIBRATION_CACHE = SMALL_DIR / "data" / "datensatz_A_embeddings.json"
DATASET_PATH = SMALL_DIR / "data" / "datensatz_A.json"


@dataclass(frozen=True)
class Candidate:
    model_id: str
    slug: str
    expected_dim: int
    reference: bool = False


CANDIDATES: list[Candidate] = [
    Candidate("openai/text-embedding-3-small", "text-embedding-3-small", 1536, reference=True),
    Candidate("openai/text-embedding-ada-002", "text-embedding-ada-002", 1536),
    Candidate("openai/text-embedding-3-large", "text-embedding-3-large", 3072),
]

# `openai/text-embedding-ada-002-v2` wurde am 2026-10-16 geprüft und ist über den
# FH-Proxy nicht abrufbar (404, Upstream: "model does not exist") — der Alias
# entfällt; es existiert praktisch nur `openai/text-embedding-ada-002`.


def cache_path(candidate: Candidate) -> Path:
    """Cache-Pfad je Kandidat; die Referenz nutzt den Kalibrierungs-Cache."""
    if candidate.reference:
        return CALIBRATION_CACHE
    return EMBED_DIR / f"{candidate.slug}.json"
