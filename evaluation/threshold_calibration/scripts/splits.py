#!/usr/bin/env python3
"""Stratifizierter 70/30-Holdout + 5-Fold-CV für die τ-Selektion (Task 10).

Selektion (Plateau-Mitte) auf Train, Report auf Test; CV stratifiziert über
Größenbänder → τ*(fold)-Verteilung. Outputs: ``results/splits/*.json|csv``.

Usage:
    uv run python -m evaluation.threshold_calibration.scripts.splits
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluation.threshold_calibration.scripts.calib_common import (
    THRESHOLD_GRID,
    load_dataset,
)
from evaluation.threshold_calibration.scripts.sweep import (
    BAND_ORDER,
    band_of,
    evaluate_sessions,
    prepare_session_data,
    select_tau_star,
)

CAL_DIR = Path(__file__).resolve().parents[1]
SMALL_DIR = CAL_DIR / "embeddings_small"
DATASET_PATH = SMALL_DIR / "data" / "datensatz_A.json"
CACHE_PATH = SMALL_DIR / "data" / "datensatz_A_embeddings.json"
OUT_DIR = SMALL_DIR / "results" / "splits"

TRAIN_FRAC = 0.7
N_FOLDS = 5


def stratified_split(
    session_sizes: dict[int, int], seed: int = 42, train_frac: float = TRAIN_FRAC
) -> tuple[list[int], list[int]]:
    """70/30-Split pro exakter Session-Größe (seeded, jede Größe in beiden Teilen)."""
    groups: dict[int, list[int]] = defaultdict(list)
    for session, size in session_sizes.items():
        groups[size].append(session)
    rng = random.Random(seed)
    train: list[int] = []
    test: list[int] = []
    for size in sorted(groups):
        ids = sorted(groups[size])
        rng.shuffle(ids)
        n = len(ids)
        if n == 1:
            train.extend(ids)
            continue
        n_train = min(n - 1, max(1, round(n * train_frac)))
        train.extend(ids[:n_train])
        test.extend(ids[n_train:])
    return sorted(train), sorted(test)


def band_stratified_folds(
    session_sizes: dict[int, int], n_folds: int = N_FOLDS, seed: int = 42
) -> list[list[int]]:
    """Round-Robin-Folds stratifiziert über die Größenbänder (seeded)."""
    by_band: dict[str, list[int]] = defaultdict(list)
    for session, size in sorted(session_sizes.items()):
        by_band[band_of(size)].append(session)
    rng = random.Random(seed)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for band in BAND_ORDER:
        ids = list(by_band.get(band, []))
        rng.shuffle(ids)
        for i, session in enumerate(ids):
            folds[i % n_folds].append(session)
    return [sorted(fold) for fold in folds]


def _mean_ari(rows: list[dict]) -> float:
    values = [r["ari"] for r in rows if r["ari"] is not None]
    return float(np.mean(values)) if values else 0.0


def _pooled(rows: list[dict], hits_key: str, pairs_key: str) -> float | None:
    total = sum(r[pairs_key] for r in rows)
    if total == 0:
        return None
    return sum(r[hits_key] for r in rows) / total


def run_splits(
    messages: list[dict],
    cache_path: Path,
    out_dir: Path,
    seed: int = 42,
    tau_star: float | None = None,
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
    by_tau = {
        tau: {row["session"]: row for row in rows}
        for tau, rows in rows_by_threshold.items()
    }
    sizes = {session: data["size"] for session, data in session_data.items()}

    def curve(ids: list[int]) -> list[float]:
        id_set = set(ids)
        return [
            _mean_ari([row for session, row in by_tau[tau].items() if session in id_set])
            for tau in grid
        ]

    def metrics_at(ids: list[int], tau: float) -> dict:
        index = min(range(len(grid)), key=lambda i: abs(grid[i] - tau))
        id_set = set(ids)
        rows = [row for session, row in by_tau[grid[index]].items() if session in id_set]
        return {
            "n_sessions": len(rows),
            "mean_ari": round(_mean_ari(rows), 6),
            "pooled_nd_recall": _pooled(rows, "nd_hits", "nd_pairs"),
            "pooled_hn_merge_rate": _pooled(rows, "hn_hits", "hn_pairs"),
            "mean_n_clusters": round(float(np.mean([r["n_clusters"] for r in rows])), 4)
            if rows
            else 0.0,
        }

    train_ids, test_ids = stratified_split(sizes, seed)
    train_curve = curve(train_ids)
    test_curve = curve(test_ids)
    tau_train = float(select_tau_star(grid, train_curve, 0.01)["mid"])
    if tau_star is None:
        tau_star = float(select_tau_star(grid, curve(list(session_data)), 0.01)["mid"])
    else:
        tau_star = float(tau_star)

    folds = band_stratified_folds(sizes, N_FOLDS, seed)
    fold_rows: list[dict] = []
    for fold_index, val_ids in enumerate(folds):
        train_ids_fold = [s for s in session_data if s not in set(val_ids)]
        if not val_ids or not train_ids_fold:
            continue
        tau_fold = float(select_tau_star(grid, curve(train_ids_fold), 0.01)["mid"])
        fold_rows.append(
            {
                "fold": fold_index,
                "n_train_sessions": len(train_ids_fold),
                "n_val_sessions": len(val_ids),
                "tau_star_fold": tau_fold,
                "val_ari_at_fold_tau": metrics_at(val_ids, tau_fold)["mean_ari"],
                "val_ari_at_global_tau": metrics_at(val_ids, tau_star)["mean_ari"],
            }
        )

    result = {
        "seed": seed,
        "algorithm": algorithm,
        "train_frac": TRAIN_FRAC,
        "n_train_sessions": len(train_ids),
        "n_test_sessions": len(test_ids),
        "tau_star_train": tau_train,
        "tau_star_global": tau_star,
        "test_at_train_tau": metrics_at(test_ids, tau_train),
        "test_at_global_tau": metrics_at(test_ids, tau_star),
        "tau_star_fold_distribution": sorted(r["tau_star_fold"] for r in fold_rows),
        "folds": fold_rows,
    }
    (out_dir / "splits.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "splits_train_curve.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.writer(fh)
        writer.writerow(["threshold", "train_mean_ari", "test_mean_ari"])
        for i, tau in enumerate(grid):
            writer.writerow([tau, round(train_curve[i], 6), round(test_curve[i], 6)])
    with (out_dir / "folds.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fold_rows[0].keys()) if fold_rows else ["fold"])
        writer.writeheader()
        for row in fold_rows:
            writer.writerow(row)
    return result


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
    result = run_splits(messages, cache, out_dir, algorithm=args.algorithm)
    print(f"  τ*(Train) = {result['tau_star_train']}, τ*(global) = {result['tau_star_global']}")
    print(f"  Test bei τ*(Train): {result['test_at_train_tau']}")
    print(f"  τ*(fold)-Verteilung: {result['tau_star_fold_distribution']}")
    print(f"  Outputs: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
