"""Ebene 1: threshold-freie Geometrie-Metriken der Embedding-Modellstudie.

Alle Metriken arbeiten auf den Session-Submatrizen aus
`sweep.prepare_session_data` (session-intern, typgleiche Paare) und benötigen
keinen Threshold.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import silhouette_score

from evaluation.threshold_calibration.scripts.calib_common import (
    load_dataset,
    load_embedding_cache,
)
from evaluation.threshold_calibration.scripts.sweep import prepare_session_data

from .study_common import CANDIDATES, DATASET_PATH, RESULTS_DIR, cache_path


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Ränge mit Tie-Mittelung (1-basiert)."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _auc(same: np.ndarray, different: np.ndarray) -> float:
    """Rank-basierte AUC (Mann-Whitney), Ties zählen 0.5."""
    ranks = _rankdata(np.concatenate([same, different]))
    n_same = len(same)
    n_diff = len(different)
    rank_sum = ranks[:n_same].sum()
    return float((rank_sum - n_same * (n_same + 1) / 2) / (n_same * n_diff))


def knn_topic_agreement(session_data: dict, k: int) -> float:
    """Mittlere Topic-Übereinstimmung mit den k ähnlichsten gleichtypigen Nachbarn."""
    per_message: list[float] = []
    for data in session_data.values():
        sim = np.asarray(data["sim"], dtype=float)
        types = data["types"]
        topics = data["topics"]
        for i in range(len(topics)):
            candidates = [j for j in range(len(topics)) if j != i and types[j] == types[i]]
            if not candidates:
                continue
            candidates.sort(key=lambda j: -sim[i, j])
            neighbors = candidates[:k]
            per_message.append(
                sum(1 for j in neighbors if topics[j] == topics[i]) / len(neighbors)
            )
    return float(np.mean(per_message)) if per_message else float("nan")


def separation_stats(session_data: dict) -> dict:
    """ΔMedian (same − diff) und rank-basierte AUC der typgleichen Paare je Session."""
    out: dict = {}
    for session, data in session_data.items():
        sim = np.asarray(data["sim"], dtype=float)
        topics = data["topics"]
        types = data["types"]
        same: list[float] = []
        different: list[float] = []
        for i in range(len(topics)):
            for j in range(i + 1, len(topics)):
                if types[i] != types[j]:
                    continue
                (same if topics[i] == topics[j] else different).append(float(sim[i, j]))
        if same and different:
            auc: float | None = _auc(np.array(same), np.array(different))
            delta: float | None = float(np.median(same) - np.median(different))
        else:
            auc = delta = None
        out[session] = {
            "delta_median": delta,
            "auc": auc,
            "n_same": len(same),
            "n_diff": len(different),
        }
    return out


def silhouette_by_topics(session_data: dict) -> float | None:
    """Cosine-Silhouette gegen die echten Topics, gemittelt über Sessions mit ≥2 Topics."""
    values: list[float] = []
    for data in session_data.values():
        topics = data["topics"]
        if len(set(topics)) < 2:
            continue
        dist = 1.0 - np.asarray(data["sim"], dtype=float)
        np.fill_diagonal(dist, 0.0)
        values.append(float(silhouette_score(dist, topics, metric="precomputed")))
    return float(np.mean(values)) if values else None


def nd_hn_medians(session_data: dict) -> dict:
    """Mediane der Similaritäten in ND-Gruppen und HN-Paaren (gepoolt über Sessions)."""
    nd_sims: list[float] = []
    hn_sims: list[float] = []
    for data in session_data.values():
        sim = np.asarray(data["sim"], dtype=float)
        position = {mid: i for i, mid in enumerate(data["ids"])}
        for groups, sink in ((data["nd_groups"], nd_sims), (data["hn_groups"], hn_sims)):
            for members in groups.values():
                idxs = [position[m] for m in members if m in position]
                for a in range(len(idxs)):
                    for b in range(a + 1, len(idxs)):
                        sink.append(float(sim[idxs[a], idxs[b]]))
    return {
        "nd_median": float(np.median(nd_sims)) if nd_sims else None,
        "hn_median": float(np.median(hn_sims)) if hn_sims else None,
        "nd_pairs": len(nd_sims),
        "hn_pairs": len(hn_sims),
    }


def pair_similarity_percentiles(
    session_data: dict, q: tuple[float, ...] = (1, 5, 25, 50, 75, 95, 99)
) -> list[float]:
    """Perzentile der Similaritäten session-interner, typgleicher Paare."""
    values: list[float] = []
    for data in session_data.values():
        sim = np.asarray(data["sim"], dtype=float)
        types = data["types"]
        for i in range(len(types)):
            for j in range(i + 1, len(types)):
                if types[i] == types[j]:
                    values.append(float(sim[i, j]))
    if not values:
        return []
    return [float(v) for v in np.percentile(values, q)]


def topic_pair_sims(session_data: dict) -> tuple[list[float], list[float]]:
    """Typgleiche Paare getrennt nach gleichem/verschiedenem Topic (für Plots)."""
    same: list[float] = []
    different: list[float] = []
    for data in session_data.values():
        sim = np.asarray(data["sim"], dtype=float)
        types = data["types"]
        topics = data["topics"]
        for i in range(len(types)):
            for j in range(i + 1, len(types)):
                if types[i] != types[j]:
                    continue
                (same if topics[i] == topics[j] else different).append(float(sim[i, j]))
    return same, different


def compute_geometry(session_data: dict) -> dict:
    """Gesamt-Geometrieresultat einer Session-Datenbasis."""
    separation = separation_stats(session_data)
    aucs = [row["auc"] for row in separation.values() if row["auc"] is not None]
    deltas = [row["delta_median"] for row in separation.values() if row["delta_median"] is not None]
    silhouette = silhouette_by_topics(session_data)
    return {
        "knn_agreement_k1": round(knn_topic_agreement(session_data, 1), 4),
        "knn_agreement_k5": round(knn_topic_agreement(session_data, 5), 4),
        "separation": {
            "mean_auc": round(float(np.mean(aucs)), 4) if aucs else None,
            "std_auc": round(float(np.std(aucs)), 4) if aucs else None,
            "mean_delta_median": round(float(np.mean(deltas)), 4) if deltas else None,
            "n_sessions": len(separation),
        },
        "silhouette": round(silhouette, 4) if silhouette is not None else None,
        "nd_hn": nd_hn_medians(session_data),
        "similarity_percentiles": pair_similarity_percentiles(session_data),
    }


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    messages = load_dataset(DATASET_PATH)

    results: dict = {}
    hist_data: dict = {}
    for candidate in CANDIDATES:
        path = cache_path(candidate)
        session_data = prepare_session_data(messages, path)
        geometry = compute_geometry(session_data)
        _, dim, _, _ = load_embedding_cache(path)
        results[candidate.slug] = {
            "model": candidate.model_id,
            "dim": dim,
            "geometry": geometry,
        }
        hist_data[candidate.slug] = topic_pair_sims(session_data)
        print(
            f"[{candidate.slug}] dim={dim} kNN@1={geometry['knn_agreement_k1']} "
            f"kNN@5={geometry['knn_agreement_k5']} "
            f"AUC={geometry['separation']['mean_auc']} "
            f"Sil={geometry['silhouette']} ND/HN={geometry['nd_hn']}"
        )

    (RESULTS_DIR / "geometry.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (slug, (same, different)) in zip(axes.flat, hist_data.items()):
        ax.hist(same, bins=40, alpha=0.6, density=True, label="gleiches Topic")
        ax.hist(different, bins=40, alpha=0.6, density=True, label="verschiedenes Topic")
        ax.set_title(slug)
        ax.set_xlabel("Cosine-Similarität")
        ax.legend(fontsize=8)
    fig.suptitle("Similaritätsverteilungen (typgleiche Paare, session-intern)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "similarity_distributions.png", dpi=150)
    print(f"Ergebnisse: {RESULTS_DIR / 'geometry.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
