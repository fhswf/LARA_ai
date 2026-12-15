"""Ebene 2: Best-erreichbares ARI je Embedding-Modell (Peak übers Threshold-Grid).

Vergleicht die Kandidaten am jeweiligen Peak der mittleren ARI-Kurve, inklusive
Grid-Fairness-Prüfung (±0.1-Erweiterung) und 5-Fold-CV (band-stratifiziert).
Der Peak dient nur dem Modellvergleich, nicht als Kalibrierungsempfehlung.
"""

from __future__ import annotations

import csv
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from evaluation.threshold_calibration.scripts.calib_common import (
    THRESHOLD_GRID,
    load_dataset,
    load_embedding_cache,
)
from evaluation.threshold_calibration.scripts.splits import band_stratified_folds
from evaluation.threshold_calibration.scripts.sweep import (
    evaluate_sessions,
    prepare_session_data,
)

from .geometry_metrics import pair_similarity_percentiles
from .study_common import CANDIDATES, DATASET_PATH, RESULTS_DIR, cache_path

GRID_STEP = 0.005
GRID_SPAN = 0.1
N_FOLDS = 5
TIE_DELTA = 0.01


def sweep_rows(
    session_data: dict, session_ids: list[int], grid: list[float]
) -> dict[float, list[dict]]:
    """Dünner Wrapper um die Produktions-Auswertung (testbar ohne Dateizugriff)."""
    return evaluate_sessions(session_data, session_ids, grid)


def _mean(values: list) -> float | None:
    present = [v for v in values if v is not None]
    return float(np.mean(present)) if present else None


def _pooled(rows: list[dict], hits_key: str, pairs_key: str) -> float | None:
    total = sum(row[pairs_key] for row in rows)
    if total == 0:
        return None
    return sum(row[hits_key] for row in rows) / total


def aggregate_by_threshold(rows_by_threshold: dict[float, list[dict]]) -> list[dict]:
    """Aggregierte Metriken je Threshold (Peak- und CV-Basis)."""
    aggregates: list[dict] = []
    for tau in sorted(rows_by_threshold):
        rows = rows_by_threshold[tau]
        aggregates.append(
            {
                "threshold": tau,
                "mean_ari": _mean([row["ari"] for row in rows]),
                "mean_f1": _mean([row["f1"] for row in rows]),
                "pooled_nd_recall": _pooled(rows, "nd_hits", "nd_pairs"),
                "pooled_hn_merge_rate": _pooled(rows, "hn_hits", "hn_pairs"),
                "mean_clusters": _mean([row["n_clusters"] for row in rows]),
                "singleton_share": _mean([row["n_singletons"] / row["n"] for row in rows]),
            }
        )
    return aggregates


def oracle_peak(aggregates: list[dict], edge_margin: int = 2) -> dict:
    """Threshold mit maximaler mittlerer ARI; Randnähe (< edge_margin Schritte) zählt als nicht-interior."""
    if not aggregates:
        raise ValueError("Keine Aggregate vorhanden")
    peak = max(aggregates, key=lambda agg: agg["mean_ari"])
    index = next(i for i, agg in enumerate(aggregates) if agg is peak)
    interior = edge_margin <= index <= len(aggregates) - 1 - edge_margin
    return {**peak, "interior": interior}


def cv_best_ari(session_data: dict, folds: list[list[int]], grid: list[float]) -> dict:
    """Best-erreichbares ARI je Fold (bei je Fold freiem Peak-Threshold)."""
    per_fold: list[float] = []
    for fold in folds:
        rows = evaluate_sessions(session_data, list(fold), list(grid))
        aggregates = aggregate_by_threshold(rows)
        per_fold.append(max(agg["mean_ari"] for agg in aggregates))
    return {
        "per_fold": per_fold,
        "mean": float(np.mean(per_fold)) if per_fold else None,
        "std": float(np.std(per_fold)) if per_fold else None,
    }


def extend_grid(grid: list[float], span: float = GRID_SPAN) -> list[float]:
    """Erweitert das Grid um ±span (Schrittweite aus dem Grid abgeleitet), nach unten bei 0.0 gedeckelt."""
    step = round(grid[1] - grid[0], 10)
    n = round(span / step)
    low = {round(max(0.0, grid[0] - (n - i) * step), 10) for i in range(n)}
    high = [round(grid[-1] + (i + 1) * step, 10) for i in range(n)]
    return sorted(low) + list(grid) + high


def _tie_key(entry: dict) -> tuple:
    silhouette = entry["silhouette"]
    return (
        entry["hn_merge"],
        -entry["nd_recall"],
        -entry["separation_auc"],
        float("inf") if silhouette is None else -silhouette,
    )


def rank_models(entries: list[dict], tie_delta: float = TIE_DELTA) -> list[dict]:
    """Ranking: Peak-ARI primär; innerhalb Δ<tie_delta entscheiden Tie-Breaker."""
    ordered = sorted(entries, key=lambda entry: -entry["peak_ari"])
    groups: list[list[dict]] = []
    for entry in ordered:
        if groups and groups[-1][0]["peak_ari"] - entry["peak_ari"] < tie_delta:
            groups[-1].append(entry)
        else:
            groups.append([entry])

    ranked: list[dict] = []
    for group in groups:
        is_tie = len(group) > 1
        if is_tie:
            group = sorted(group, key=_tie_key)
        rank = len(ranked) + 1
        for entry in group:
            ranked.append({**entry, "tie": is_tie, "rank": rank})
    return ranked


def _percentile_dict(session_data: dict) -> dict:
    values = pair_similarity_percentiles(session_data)
    keys = ("p1", "p5", "p25", "p50", "p75", "p95", "p99")
    return dict(zip(keys, values))


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    messages = load_dataset(DATASET_PATH)

    candidates_result: dict = {}
    curves: dict = {}
    entries: list[dict] = []

    for candidate in CANDIDATES:
        path = cache_path(candidate)
        session_data = prepare_session_data(messages, path)
        grid = list(THRESHOLD_GRID)
        rows = sweep_rows(session_data, list(session_data), grid)
        aggregates = aggregate_by_threshold(rows)
        peak = oracle_peak(aggregates)
        extended = False
        attempts = 0
        while not peak["interior"] and attempts < 3:
            grid = extend_grid(grid)
            rows = sweep_rows(session_data, list(session_data), grid)
            aggregates = aggregate_by_threshold(rows)
            peak = oracle_peak(aggregates)
            extended = True
            attempts += 1

        folds = band_stratified_folds(
            {sid: data["size"] for sid, data in session_data.items()},
            n_folds=N_FOLDS,
            seed=42,
        )
        cv = cv_best_ari(session_data, folds, grid)
        percentiles = _percentile_dict(session_data)
        _, dim, _, _ = load_embedding_cache(path)

        candidates_result[candidate.slug] = {
            "model": candidate.model_id,
            "dim": dim,
            "grid": {
                "min": grid[0],
                "max": grid[-1],
                "extended": extended,
                **{k: v for k, v in percentiles.items() if k in ("p5", "p95")},
            },
            "peak": peak,
            "cv": cv,
            "similarity_percentiles": percentiles,
            "aggregates": aggregates,
        }
        curves[candidate.slug] = [
            (agg["threshold"], agg["mean_ari"]) for agg in aggregates
        ]
        entries.append(
            {
                "model": candidate.slug,
                "peak_ari": peak["mean_ari"],
                "hn_merge": peak["pooled_hn_merge_rate"],
                "nd_recall": peak["pooled_nd_recall"],
                "separation_auc": None,
                "silhouette": None,
            }
        )
        print(
            f"[{candidate.slug}] dim={dim} peak_ari={peak['mean_ari']:.4f} "
            f"@ τ={peak['threshold']} (interior={peak['interior']}, extended={extended}) "
            f"cv={cv['mean']:.4f}±{cv['std']:.4f} "
            f"hn_merge={peak['pooled_hn_merge_rate']}"
        )

    geometry = json.loads((RESULTS_DIR / "geometry.json").read_text(encoding="utf-8"))
    for entry in entries:
        geo = geometry[entry["model"]]["geometry"]
        entry["separation_auc"] = geo["separation"]["mean_auc"]
        entry["silhouette"] = geo["silhouette"]

    ranking = rank_models(entries)

    comparison = {
        "grid_step": GRID_STEP,
        "candidates": candidates_result,
        "ranking": ranking,
    }
    (RESULTS_DIR / "comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with (RESULTS_DIR / "comparison.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "model",
                "dim",
                "peak_threshold",
                "peak_ari",
                "cv_mean",
                "cv_std",
                "mean_f1",
                "pooled_nd_recall",
                "pooled_hn_merge_rate",
                "mean_clusters",
                "rank",
                "tie",
            ]
        )
        for row in ranking:
            peak = candidates_result[row["model"]]["peak"]
            cv = candidates_result[row["model"]]["cv"]
            writer.writerow(
                [
                    row["model"],
                    candidates_result[row["model"]]["dim"],
                    peak["threshold"],
                    f"{peak['mean_ari']:.4f}",
                    f"{cv['mean']:.4f}",
                    f"{cv['std']:.4f}",
                    f"{peak['mean_f1']:.4f}",
                    f"{peak['pooled_nd_recall']:.4f}",
                    f"{peak['pooled_hn_merge_rate']:.4f}",
                    f"{peak['mean_clusters']:.2f}" if peak["mean_clusters"] is not None else "",
                    row["rank"],
                    row["tie"],
                ]
            )

    fig, ax = plt.subplots(figsize=(10, 6))
    for slug, curve in curves.items():
        thresholds = [t for t, _ in curve]
        ari = [a for _, a in curve]
        ax.plot(thresholds, ari, label=slug)
        peak = candidates_result[slug]["peak"]
        ax.scatter([peak["threshold"]], [peak["mean_ari"]], marker="x", color="black", zorder=5)
    ax.set_xlabel("Threshold τ")
    ax.set_ylabel("Mittlere ARI")
    ax.set_title("Best-erreichbares ARI je Embedding-Modell (Peak markiert)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "ari_vs_threshold.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [f"{row['model']} (Rang {row['rank']}{', Gleichstand' if row['tie'] else ''})" for row in ranking]
    values = [row["peak_ari"] for row in ranking]
    ax.barh(labels[::-1], values[::-1], color="#4477aa")
    ax.set_xlabel("Peak-ARI")
    ax.set_title("Modell-Ranking (Peak-ARI mit Tie-Breakern)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "ranking.png", dpi=150)

    print("\nRanking:")
    for row in ranking:
        tie = " (Gleichstand, Tie-Breaker)" if row["tie"] else ""
        print(
            f"  {row['rank']}. {row['model']}: peak_ari={row['peak_ari']:.4f}{tie} "
            f"[hn_merge={row['hn_merge']}, nd_recall={row['nd_recall']}, "
            f"auc={row['separation_auc']}, sil={row['silhouette']}]"
        )
    print(f"\nErgebnisse: {RESULTS_DIR / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
