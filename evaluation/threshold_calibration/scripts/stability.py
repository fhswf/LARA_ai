#!/usr/bin/env python3
"""Bootstrap-CIs, gepaarter Bootstrap und Reihenfolge-Permutationen (Task 10).

Session-Bootstrap (n=1000) → 95%-CI des Mittel-ARI je τ; gepaarter Bootstrap
zwischen benachbarten τ → P(τ₂ besser); Permutationstest bei τ* (100 seeded
Reihenfolge-Shuffles). Outputs: ``results/stability/*.json|csv|png``.

Usage:
    uv run python -m evaluation.threshold_calibration.scripts.stability
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from evaluation.threshold_calibration.scripts.calib_common import (
    THRESHOLD_GRID,
    load_dataset,
)
from evaluation.threshold_calibration.scripts.sweep import (
    evaluate_sessions,
    prepare_session_data,
    score_session,
)

CAL_DIR = Path(__file__).resolve().parents[1]
SMALL_DIR = CAL_DIR / "embeddings_small"
DATASET_PATH = SMALL_DIR / "data" / "datensatz_A.json"
CACHE_PATH = SMALL_DIR / "data" / "datensatz_A_embeddings.json"
RECOMMENDATION_PATH = SMALL_DIR / "results" / "sweep" / "recommendation.json"
OUT_DIR = SMALL_DIR / "results" / "stability"

N_BOOTSTRAP = 1000
N_PERMUTATIONS = 100


def bootstrap_ci(
    values: list[float], n: int = N_BOOTSTRAP, seed: int = 42, alpha: float = 0.05
) -> tuple[float, float]:
    """95%-Perzentil-CI des Mittelwerts (Session-Resampling, seeded)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n, arr.size))
    means = arr[idx].mean(axis=1)
    return (
        float(np.percentile(means, 100 * alpha / 2)),
        float(np.percentile(means, 100 * (1 - alpha / 2))),
    )


def paired_bootstrap_p(
    a_values: list[float], b_values: list[float], n: int = N_BOOTSTRAP, seed: int = 42
) -> tuple[float, float]:
    """P(Mittel(b) > Mittel(a)) via gepaartem Session-Bootstrap + mittleres Δ."""
    a = np.asarray(a_values, dtype=float)
    b = np.asarray(b_values, dtype=float)
    delta = b - a
    if delta.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, delta.size, size=(n, delta.size))
    means = delta[idx].mean(axis=1)
    return float(np.mean(means > 0)), float(delta.mean())


def run_stability(
    messages: list[dict],
    cache_path: Path,
    out_dir: Path,
    tau_star: float | None = None,
    recommendation_path: Path | None = None,
    seed: int = 42,
    n_bootstrap: int = N_BOOTSTRAP,
    n_permutations: int = N_PERMUTATIONS,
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

    if tau_star is None:
        rec_path = Path(recommendation_path or RECOMMENDATION_PATH)
        if not rec_path.exists():
            raise RuntimeError(
                f"τ* nicht übergeben und {rec_path} fehlt — zuerst sweep ausführen"
            )
        tau_star = float(
            json.loads(rec_path.read_text(encoding="utf-8"))["tau_star"]
        )
    else:
        tau_star = float(tau_star)
    tau_value = float(tau_star)
    tau_index = min(range(len(grid)), key=lambda i: abs(grid[i] - tau_value))
    tau_star = grid[tau_index]

    ci_rows = []
    per_tau_aris: dict[float, list[float]] = {}
    for tau in grid:
        aris = [r["ari"] or 0.0 for r in rows_by_threshold[tau]]
        per_tau_aris[tau] = aris
        lo, hi = bootstrap_ci(aris, n=n_bootstrap, seed=seed)
        ci_rows.append(
            {
                "threshold": tau,
                "mean_ari": round(float(np.mean(aris)), 6),
                "ci_lo": round(lo, 6),
                "ci_hi": round(hi, 6),
            }
        )
    with (out_dir / "ci_by_threshold.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ci_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ci_rows)

    paired_rows = []
    for tau, tau_next in itertools.pairwise(grid):
        p_better, mean_delta = paired_bootstrap_p(
            per_tau_aris[tau], per_tau_aris[tau_next], n=n_bootstrap, seed=seed
        )
        paired_rows.append(
            {
                "threshold": tau,
                "threshold_next": round(tau_next, 4),
                "p_better": round(p_better, 4),
                "mean_delta": round(mean_delta, 6),
            }
        )
    with (out_dir / "paired_bootstrap.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.DictWriter(fh, fieldnames=list(paired_rows[0].keys()))
        writer.writeheader()
        writer.writerows(paired_rows)

    permutation_means: list[float] = []
    for k in range(n_permutations):
        rng = random.Random(seed * 1000 + k)
        aris = []
        for data in session_data.values():
            order = list(range(len(data["ids"])))
            rng.shuffle(order)
            row = score_session(data, tau_star, order, algorithm=algorithm)
            aris.append(row["ari"] or 0.0)
        permutation_means.append(float(np.mean(aris)))
    permutation = {
        "tau_star": tau_star,
        "n_permutations": n_permutations,
        "mean": float(np.mean(permutation_means)),
        "std": float(np.std(permutation_means)),
        "p05": float(np.percentile(permutation_means, 5)),
        "p95": float(np.percentile(permutation_means, 95)),
        "min": float(np.min(permutation_means)),
        "max": float(np.max(permutation_means)),
    }
    (out_dir / "order_permutation.json").write_text(
        json.dumps(permutation, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    star_index = grid.index(tau_star)
    result = {
        "tau_star": tau_star,
        "algorithm": algorithm,
        "n_bootstrap": n_bootstrap,
        "n_permutations": n_permutations,
        "ci_at_tau_star": {
            "mean_ari": ci_rows[star_index]["mean_ari"],
            "ci_lo": ci_rows[star_index]["ci_lo"],
            "ci_hi": ci_rows[star_index]["ci_hi"],
        },
        "permutation": permutation,
    }
    (out_dir / "stability.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    means = [row["mean_ari"] for row in ci_rows]
    lows = [row["ci_lo"] for row in ci_rows]
    highs = [row["ci_hi"] for row in ci_rows]
    ax.plot(grid, means, label="Mittel-ARI")
    ax.fill_between(grid, lows, highs, alpha=0.25, label="95%-CI (Bootstrap)")
    ax.axvline(tau_star, color="k", alpha=0.4, label=f"τ* = {tau_star}")
    ax.set_xlabel("threshold τ")
    ax.set_ylabel("ARI")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "stability_ci.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(permutation_means, bins=20, alpha=0.8)
    ax.axvline(permutation["mean"], color="k", linestyle="--", label="Mittel")
    ax.set_xlabel("Mittel-ARI bei τ* (permutierte Reihenfolge)")
    ax.set_ylabel("Häufigkeit")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "order_permutation.png", dpi=120)
    plt.close(fig)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--recommendation", type=Path, default=None)
    parser.add_argument(
        "--algorithm", choices=("greedy", "hac"), default="greedy"
    )
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS)
    args = parser.parse_args(argv)

    dataset = args.dataset or DATASET_PATH
    cache = args.cache or CACHE_PATH
    out_dir = args.out_dir or OUT_DIR

    if not cache.exists():
        print(f"❌ {cache} fehlt — zuerst embed_and_cache ausführen")
        return 1
    messages = load_dataset(dataset)
    result = run_stability(
        messages,
        cache,
        out_dir,
        recommendation_path=args.recommendation,
        n_bootstrap=args.n_bootstrap,
        n_permutations=args.n_permutations,
        algorithm=args.algorithm,
    )
    print(f"  τ* = {result['tau_star']}, CI: {result['ci_at_tau_star']}")
    print(f"  Permutation: {result['permutation']}")
    print(f"  Outputs: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
