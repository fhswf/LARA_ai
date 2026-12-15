#!/usr/bin/env python3
"""Threshold-Sweep für datensatz_A (Threshold-Kalibrierung).

Clustert für jeden τ aus dem Grid alle Sessions mit der Produktionslogik
(Ground-Truth-Types) und schreibt per-Session-Metriken, Aggregat-CSVs,
Plateau-Selektion, Recommendation und Plots.

Usage:
    uv run python -m evaluation.threshold_calibration.scripts.sweep
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from evaluation.threshold_calibration.scripts.calib_common import (
    THRESHOLD_GRID,
    align_vectors,
    cluster_metrics,
    cluster_session,
    group_by_session,
    load_dataset,
    load_embedding_cache,
    pairwise_metrics,
    plateau_center,
    similarity_matrix,
    tag_groups,
)

CAL_DIR = Path(__file__).resolve().parents[1]
SMALL_DIR = CAL_DIR / "embeddings_small"
DATASET_PATH = SMALL_DIR / "data" / "datensatz_A.json"
CACHE_PATH = SMALL_DIR / "data" / "datensatz_A_embeddings.json"
OUT_DIR = SMALL_DIR / "results" / "sweep"

BAND_ORDER = ("klein", "mittel", "gross")
WEIGHTS_25_50_25 = {"klein": 0.25, "mittel": 0.5, "gross": 0.25}
EPS_LEVELS = (0.005, 0.01, 0.02)


def band_of(size: int) -> str:
    if size <= 18:
        return "klein"
    if size <= 40:
        return "mittel"
    return "gross"


def select_tau_star(thresholds: list[float], values: list[float], eps: float) -> dict:
    """Plateau-Mitte um das Maximum herum (Wrapper um plateau_center)."""
    return plateau_center(thresholds, values, eps)


def _group_pair_counts(groups: dict[str, list[str]], cluster_of: dict[str, int]) -> tuple[int, int]:
    hits = total = 0
    for members in groups.values():
        present = [m for m in members if m in cluster_of]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                total += 1
                hits += int(cluster_of[present[i]] == cluster_of[present[j]])
    return hits, total


def _mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return float(np.mean(present)) if present else None


def _r(value: float | None, ndigits: int = 6) -> str:
    return "" if value is None else str(round(value, ndigits))


def _pooled(rows: list[dict], hits_key: str, pairs_key: str) -> float | None:
    total = sum(row[pairs_key] for row in rows)
    if total == 0:
        return None
    return sum(row[hits_key] for row in rows) / total


def prepare_session_data(messages: list[dict], cache_path: Path) -> dict[int, dict]:
    """Session-id -> Clustering-Inputs (ids, sim-Submatrix, Typen, Gruppen)."""
    sessions = group_by_session(messages)
    all_ids = [m["id"] for m in messages]
    _, _, cache_ids, matrix = load_embedding_cache(cache_path)
    vectors = align_vectors(all_ids, cache_ids, matrix)
    sim = similarity_matrix(vectors)
    position = {mid: i for i, mid in enumerate(all_ids)}
    session_data: dict[int, dict] = {}
    for session, msgs in sessions.items():
        sids = [m["id"] for m in msgs]
        sidx = [position[i] for i in sids]
        session_data[session] = {
            "ids": sids,
            "size": len(sids),
            "band": band_of(len(sids)),
            "types": [m["labels"]["true_type"] for m in msgs],
            "topics": [m["labels"]["true_topic_id"] for m in msgs],
            "sim": sim[np.ix_(sidx, sidx)],
            "nd_groups": tag_groups(msgs, "nd_group:"),
            "hn_groups": tag_groups(msgs, "hn_pair:"),
        }
    return session_data


def score_session(
    data: dict,
    tau: float,
    order: list[int] | None = None,
    algorithm: str = "greedy",
) -> dict:
    """Cluster eine Session bei τ (optional in permutierter Reihenfolge) und score sie."""
    idxs = list(range(len(data["ids"]))) if order is None else list(order)
    ids = [data["ids"][i] for i in idxs]
    sim = data["sim"][np.ix_(idxs, idxs)]
    types = [data["types"][i] for i in idxs]
    topics = [data["topics"][i] for i in idxs]
    cluster_of = cluster_session(ids, sim, types, tau, algorithm=algorithm)
    pred = [cluster_of[i] for i in ids]
    cm = cluster_metrics(topics, pred)
    pm = pairwise_metrics(ids, topics, types, cluster_of)
    counts = Counter(pred)
    nd_hits, nd_pairs = _group_pair_counts(data["nd_groups"], cluster_of)
    hn_hits, hn_pairs = _group_pair_counts(data["hn_groups"], cluster_of)
    return {
        "size": data["size"],
        "band": data["band"],
        "n": data["size"],
        "n_topics": len(set(data["topics"])),
        "n_clusters": len(counts),
        "n_singletons": sum(1 for c in counts.values() if c == 1),
        "largest_share": max(counts.values()) / data["size"],
        "ari": cm["ari"],
        "nmi": cm["nmi"],
        "ami": cm["ami"],
        "precision": pm["precision"],
        "recall": pm["recall"],
        "f1": pm["f1"],
        "nd_hits": nd_hits,
        "nd_pairs": nd_pairs,
        "hn_hits": hn_hits,
        "hn_pairs": hn_pairs,
    }


def evaluate_sessions(
    session_data: dict[int, dict],
    session_ids: list[int],
    grid: list[float],
    algorithm: str = "greedy",
) -> dict[float, list[dict]]:
    """Rows je τ über die gegebenen Sessions (deterministisch, ohne Cache-Zugriff)."""
    rows_by_threshold: dict[float, list[dict]] = defaultdict(list)
    for tau in grid:
        for session in session_ids:
            row = score_session(session_data[session], tau, algorithm=algorithm)
            row["threshold"] = tau
            row["session"] = session
            rows_by_threshold[tau].append(row)
    return dict(rows_by_threshold)


def _aggregate(rows: list[dict], scope: str, key: str) -> dict:
    return {
        "scope": scope,
        "key": key,
        "n_sessions": len(rows),
        "mean_ari": _mean([row["ari"] for row in rows]),
        "mean_f1": _mean([row["f1"] for row in rows]),
        "mean_precision": _mean([row["precision"] for row in rows]),
        "mean_recall": _mean([row["recall"] for row in rows]),
        "pooled_nd_recall": _pooled(rows, "nd_hits", "nd_pairs"),
        "pooled_hn_merge_rate": _pooled(rows, "hn_hits", "hn_pairs"),
        "mean_clusters": _mean([row["n_clusters"] for row in rows]),
        "singleton_share": _mean([row["n_singletons"] / row["n"] for row in rows]),
        "mean_largest_share": _mean([row["largest_share"] for row in rows]),
    }


def sweep(
    messages: list[dict],
    cache_path: Path,
    out_dir: Path,
    grid: list[float] | None = None,
    algorithm: str = "greedy",
) -> dict:
    grid = list(grid or THRESHOLD_GRID)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    session_data = prepare_session_data(messages, cache_path)
    rows_by_threshold = evaluate_sessions(
        session_data, list(session_data), grid, algorithm=algorithm
    )

    per_session_rows: list[dict] = [
        row for tau in grid for row in rows_by_threshold[tau]
    ]

    fields = list(per_session_rows[0].keys())
    with (out_dir / "sweep_per_session.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in per_session_rows:
            writer.writerow(
                {k: (_r(v) if isinstance(v, float) else v) for k, v in row.items()}
            )

    aggregate_rows: list[dict] = []
    uniform_ari: list[float | None] = []
    uniform_f1: list[float | None] = []
    maximin_curve: list[float] = []
    maximin_thresholds: list[float] = []
    for tau in grid:
        rows = rows_by_threshold[tau]
        uniform = _aggregate(rows, "uniform", "")
        uniform_ari.append(uniform["mean_ari"])
        uniform_f1.append(uniform["mean_f1"])
        aggregate_rows.append({"threshold": tau, **uniform})
        band_means: dict[str, float] = {}
        for band in BAND_ORDER:
            band_rows = [r for r in rows if r["band"] == band]
            if not band_rows:
                continue
            agg = _aggregate(band_rows, "band", band)
            band_means[band] = agg["mean_ari"] or 0.0
            aggregate_rows.append({"threshold": tau, **agg})
        for size in sorted({r["size"] for r in rows}):
            size_rows = [r for r in rows if r["size"] == size]
            agg = _aggregate(size_rows, "size", str(size))
            aggregate_rows.append({"threshold": tau, **agg})
        if band_means:
            worst_band = min(band_means, key=lambda b: band_means[b])
            agg = _aggregate(rows, "maximin", worst_band)
            agg["mean_ari"] = min(band_means.values())
            aggregate_rows.append({"threshold": tau, **agg})
            maximin_curve.append(min(band_means.values()))
            maximin_thresholds.append(tau)
        weights = {b: WEIGHTS_25_50_25[b] for b in band_means}
        total_weight = sum(weights.values())
        weighted_ari = sum(band_means[b] * w for b, w in weights.items()) / total_weight
        agg = _aggregate(rows, "weighted_25_50_25", "")
        agg["mean_ari"] = weighted_ari
        aggregate_rows.append({"threshold": tau, **agg})

    agg_fields = [
        "threshold", "scope", "key", "n_sessions", "mean_ari", "mean_f1",
        "mean_precision", "mean_recall", "pooled_nd_recall", "pooled_hn_merge_rate",
        "mean_clusters", "singleton_share", "mean_largest_share",
    ]
    with (out_dir / "sweep_aggregates.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=agg_fields)
        writer.writeheader()
        for row in aggregate_rows:
            writer.writerow(
                {
                    k: (_r(v) if isinstance(v, float) else v)
                    for k, v in row.items()
                }
            )

    ari_values = [v if v is not None else 0.0 for v in uniform_ari]
    f1_values = [v if v is not None else 0.0 for v in uniform_f1]
    selection = {
        "ari": {
            f"eps_{eps}": select_tau_star(grid, ari_values, eps) for eps in EPS_LEVELS
        },
        "f1": {
            f"eps_{eps}": select_tau_star(grid, f1_values, eps) for eps in EPS_LEVELS
        },
        "maximin": {
            "threshold": maximin_thresholds[int(np.argmax(maximin_curve))] if maximin_curve else None,
            "value": max(maximin_curve) if maximin_curve else None,
        },
    }
    (out_dir / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    primary = selection["ari"]["eps_0.01"]
    tau_star = primary["mid"]
    tau_index = min(range(len(grid)), key=lambda i: abs(grid[i] - tau_star))
    rows_at_star = rows_by_threshold[grid[tau_index]]
    constraints = {
        "nd_recall": _pooled(rows_at_star, "nd_hits", "nd_pairs"),
        "hn_merge_rate": _pooled(rows_at_star, "hn_hits", "hn_pairs"),
    }
    recommendation = {
        "tau_star": tau_star,
        "algorithm": algorithm,
        "metric": "uniform_mean_ari",
        "eps": 0.01,
        "plateau": primary,
        "constraints": {
            k: (round(v, 6) if v is not None else None) for k, v in constraints.items()
        },
        "alternatives": [
            {
                "tau": selection["f1"]["eps_0.01"]["mid"],
                "metric": "uniform_mean_f1_plateau_mid",
            },
            {
                "tau": selection["maximin"]["threshold"],
                "metric": "maximin_band_ari",
            },
        ],
        "n_sessions": len(session_data),
        "grid": {"start": grid[0], "stop": grid[-1], "step": grid[1] - grid[0], "n": len(grid)},
    }
    (out_dir / "recommendation.json").write_text(
        json.dumps(recommendation, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Plots
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(grid, ari_values, label="ARI (uniform)")
    ax.plot(grid, f1_values, label="F1 (uniform)")
    nd_curve = [
        _pooled(rows_by_threshold[t], "nd_hits", "nd_pairs") or 0.0 for t in grid
    ]
    hn_curve = [
        _pooled(rows_by_threshold[t], "hn_hits", "hn_pairs") or 0.0 for t in grid
    ]
    ax.plot(grid, nd_curve, label="ND-Recall (pooled)", linestyle="--")
    ax.plot(grid, hn_curve, label="HN-Merge-Rate (pooled)", linestyle=":")
    ax.axvline(tau_star, color="k", alpha=0.4, label=f"τ* = {tau_star}")
    ax.set_xlabel("threshold τ")
    ax.set_ylabel("score")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "metrics_vs_threshold.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    size_curves: dict[int, list[float]] = {}
    for tau in grid:
        per_size: dict[int, list[float]] = defaultdict(list)
        for row in rows_by_threshold[tau]:
            per_size[row["size"]].append(row["ari"] or 0.0)
        for size, values in per_size.items():
            size_curves.setdefault(size, []).append(float(np.mean(values)))
    for size in sorted(size_curves):
        ax.plot(grid, size_curves[size], alpha=0.7, label=str(size))
    ax.set_xlabel("threshold τ")
    ax.set_ylabel("mean ARI")
    ax.set_title("ARI je Session-Größe")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "ari_by_size.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    uniform_rows = [
        _aggregate(rows_by_threshold[t], "uniform", "") for t in grid
    ]
    ax.plot(grid, [r["mean_clusters"] or 0.0 for r in uniform_rows], label="Ø Cluster")
    ax.plot(grid, [r["singleton_share"] or 0.0 for r in uniform_rows], label="Singleton-Anteil")
    ax.plot(grid, [r["mean_largest_share"] or 0.0 for r in uniform_rows], label="größter Cluster (Ø)")
    ax.axvline(tau_star, color="k", alpha=0.4)
    ax.set_xlabel("threshold τ")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "clusters_vs_threshold.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(grid, nd_curve, label="ND-Recall (pooled)")
    ax.plot(grid, hn_curve, label="HN-Merge-Rate (pooled)")
    ax.axvline(tau_star, color="k", alpha=0.4)
    ax.set_xlabel("threshold τ")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "nd_hn_vs_threshold.png", dpi=120)
    plt.close(fig)

    return {
        "tau_star": tau_star,
        "algorithm": algorithm,
        "selection": selection,
        "recommendation": recommendation,
        "n_sessions": len(session_data),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--algorithm", choices=("greedy", "hac"), default="greedy"
    )
    args = parser.parse_args(argv)

    dataset = args.dataset or DATASET_PATH
    cache = args.cache or CACHE_PATH
    out_dir = args.out_dir or OUT_DIR

    if not cache.exists():
        print(f"❌ {cache} fehlt — zuerst embed_and_cache ausführen")
        return 1
    messages = load_dataset(dataset)
    result = sweep(messages, cache, out_dir, algorithm=args.algorithm)
    rec = result["recommendation"]
    print(f"  τ* = {rec['tau_star']} (uniformer Mittel-ARI, Plateau-Mitte eps=0.01)")
    print(f"  Constraints @τ*: {rec['constraints']}")
    print(f"  Outputs: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
