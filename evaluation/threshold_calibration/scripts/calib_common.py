"""Shared helpers for the datensatz_A threshold calibration.

Pure functions only (no I/O side effects beyond load/save helpers) so the
metrics are unit-testable offline. The clustering itself is delegated to the
production implementation ``backend.services.clustering.greedy_cluster_by_type``
(imported lazily to keep dataset tooling independent of backend settings).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

DEFAULT_GRID_START = 0.15
DEFAULT_GRID_STOP = 0.65
DEFAULT_GRID_STEP = 0.005


def threshold_grid(
    start: float = DEFAULT_GRID_START,
    stop: float = DEFAULT_GRID_STOP,
    step: float = DEFAULT_GRID_STEP,
) -> list[float]:
    """Inclusive threshold grid, rounded to 4 decimals (float-noise free)."""
    n = round((stop - start) / step)
    return [round(start + i * step, 4) for i in range(n + 1)]


THRESHOLD_GRID: list[float] = threshold_grid()


# --------------------------------------------------------------------------
# Embeddings / similarity
# --------------------------------------------------------------------------


def similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Cosine similarity matrix (rows must be normalized first)."""
    if len(embeddings) == 0:
        return np.empty((0, 0), dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (embeddings / norms) @ (embeddings / norms).T


def load_embedding_cache(path: Path) -> tuple[str, int, list[str], np.ndarray]:
    """Load ``{model, dim, ids, vectors}`` JSON cache -> (model, dim, ids, matrix)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    matrix = np.asarray(data["vectors"], dtype=np.float32)
    if matrix.shape[0] != len(data["ids"]):
        raise ValueError(f"Cache {path}: ids/vectors mismatch")
    return data["model"], int(data["dim"]), list(data["ids"]), matrix


def save_embedding_cache(
    path: Path, model: str, dim: int, ids: list[str], matrix: np.ndarray
) -> None:
    """Write an embedding cache as JSON (deterministic key order)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "dim": int(dim),
        "ids": ids,
        "vectors": np.asarray(matrix, dtype=np.float32).tolist(),
    }
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def align_vectors(
    ids: list[str], cache_ids: list[str], matrix: np.ndarray
) -> np.ndarray:
    """Reorder cached vectors to match ``ids``; raise KeyError on any missing id."""
    idx = {cid: i for i, cid in enumerate(cache_ids)}
    missing = [i for i in ids if i not in idx]
    if missing:
        raise KeyError(f"ids missing from embedding cache: {missing[:5]} (+{max(0, len(missing) - 5)} more)")
    return np.asarray([matrix[idx[i]] for i in ids], dtype=np.float32)


# --------------------------------------------------------------------------
# Clustering
# --------------------------------------------------------------------------


def cluster_session(
    ids: list[str],
    sim: np.ndarray,
    types: list[str],
    threshold: float,
    algorithm: str = "greedy",
) -> dict[str, int]:
    """Cluster one session with the selected complete-linkage algorithm.

    Returns msg-id -> cluster index. Messages ignored by the type split
    (e.g. "Unklassifiziert") receive unique negative indices so they never
    count as co-clustered.
    """
    from backend.services.clustering import cluster_by_type

    clusters = cluster_by_type(
        list(ids), sim, list(types), threshold, algorithm=algorithm
    )
    cluster_of: dict[str, int] = {}
    for cidx, members in enumerate(clusters):
        for member in members:
            cluster_of[member] = cidx
    for idx, mid in enumerate(ids):
        if mid not in cluster_of:
            cluster_of[mid] = -(idx + 1)
    return cluster_of


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def pairwise_metrics(
    ids: list[str],
    true_topics: list[int],
    true_types: list[str],
    cluster_of: dict[str, int],
) -> dict[str, float | int]:
    """Pairwise P/R/F1 over same-type pairs (positive = same topic).

    Cross-type pairs are excluded: the production clustering never mixes
    types, so those pairs carry no signal about the threshold.
    """
    tp = fp = fn = 0
    n = len(ids)
    for i in range(n):
        for j in range(i + 1, n):
            if true_types[i] != true_types[j]:
                continue
            same_topic = true_topics[i] == true_topics[j]
            same_cluster = cluster_of[ids[i]] == cluster_of[ids[j]]
            if same_topic and same_cluster:
                tp += 1
            elif same_topic and not same_cluster:
                fn += 1
            elif not same_topic and same_cluster:
                fp += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def cluster_metrics(true_labels: list, pred_labels: list) -> dict[str, float | None]:
    """ARI / NMI / AMI between two label assignments (None if not computable)."""
    def _sk(fn, *args):
        try:
            return float(fn(*args))
        except ValueError:
            return None

    return {
        "ari": _sk(adjusted_rand_score, true_labels, pred_labels),
        "nmi": _sk(normalized_mutual_info_score, true_labels, pred_labels),
        "ami": _sk(adjusted_mutual_info_score, true_labels, pred_labels),
    }


def _group_pair_fraction(
    groups: dict[str, list[str]],
    cluster_of: dict[str, int],
    want_same: bool,
) -> float | None:
    hits = total = 0
    for members in groups.values():
        present = [m for m in members if m in cluster_of]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                total += 1
                same = cluster_of[present[i]] == cluster_of[present[j]]
                hits += int(same) if want_same else int(not same)
    if total == 0:
        return None
    return hits / total


def nd_group_recall(
    nd_groups: dict[str, list[str]], cluster_of: dict[str, int]
) -> float | None:
    """Fraction of within-group near-duplicate pairs merged into one cluster."""
    return _group_pair_fraction(nd_groups, cluster_of, want_same=True)


def hn_merge_rate(
    hn_pairs: dict[str, list[str]], cluster_of: dict[str, int]
) -> float | None:
    """Fraction of hard-negative pairs (wrongly) merged into one cluster."""
    return _group_pair_fraction(hn_pairs, cluster_of, want_same=True)


# --------------------------------------------------------------------------
# Plateau selection
# --------------------------------------------------------------------------


def plateau_center(
    thresholds: list[float], values: list[float], eps: float
) -> dict:
    """Contiguous run around the max with value >= max - eps; return its center."""
    arr = np.asarray(values, dtype=float)
    thr = np.asarray(thresholds, dtype=float)
    peak = int(np.argmax(arr))
    cutoff = arr[peak] - eps
    left = peak
    while left - 1 >= 0 and arr[left - 1] >= cutoff:
        left -= 1
    right = peak
    while right + 1 < len(arr) and arr[right + 1] >= cutoff:
        right += 1
    return {
        "eps": eps,
        "peak_threshold": float(thr[peak]),
        "peak_value": float(arr[peak]),
        "start": float(thr[left]),
        "end": float(thr[right]),
        "mid": round(float((thr[left] + thr[right]) / 2), 4),
        "n": int(right - left + 1),
        "min_value": float(arr[left : right + 1].min()),
    }


# --------------------------------------------------------------------------
# Dataset helpers
# --------------------------------------------------------------------------


def load_dataset(path: Path) -> list[dict]:
    """Load a message list JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError(f"{path}: expected a JSON array of messages")
    return data


def group_by_session(messages: list[dict]) -> dict[int, list[dict]]:
    """Session-id -> messages, both sorted for determinism."""
    sessions: dict[int, list[dict]] = {}
    for msg in messages:
        sessions.setdefault(int(msg["session"]), []).append(msg)
    for msgs in sessions.values():
        msgs.sort(key=lambda m: (int(m["session"]), m["id"]))
    return dict(sorted(sessions.items()))


def tag_groups(messages: list[dict], prefix: str) -> dict[str, list[str]]:
    """Collect message ids by ``notes`` tag token like ``nd_group:<ID>``."""
    groups: dict[str, list[str]] = {}
    for msg in messages:
        for token in str(msg.get("notes", "")).split():
            if token.startswith(prefix) and len(token) > len(prefix):
                groups.setdefault(token[len(prefix):], []).append(msg["id"])
    return groups
