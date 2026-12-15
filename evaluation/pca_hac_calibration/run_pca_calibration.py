"""Offline PCA-HAC calibration on datensatz_A.

The PCA is fitted only on training sessions, separately per message type.
The threshold is calibrated on training data and evaluated on held-out test
sessions. No LLM or embedding API is called.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from evaluation.threshold_calibration.scripts.calib_common import (
    align_vectors,
    group_by_session,
    load_dataset,
    load_embedding_cache,
    plateau_center,
    similarity_matrix,
    tag_groups,
)
from evaluation.threshold_calibration.scripts.splits import (
    band_stratified_folds,
    stratified_split,
)
from evaluation.threshold_calibration.scripts.sweep import (
    band_of,
    evaluate_sessions,
    score_session,
)

DATASET_PATH = Path(
    "evaluation/threshold_calibration/embeddings_small/data/datensatz_A.json"
)
CACHE_PATH = Path(
    "evaluation/threshold_calibration/embeddings_large/data/"
    "datensatz_A_embeddings.json"
)
OUT_DIR = Path("evaluation/pca_hac_calibration/results")
DEFAULT_DIMENSIONS = (8, 16, 32, 64, 128, 256, 512)
DEFAULT_MAX_COMPONENTS = 512
N_FOLDS = 5
N_BOOTSTRAP = 1000
N_PERMUTATIONS = 100


def _mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


def _pooled(rows: list[dict], hits_key: str, pairs_key: str) -> float | None:
    total = sum(row[pairs_key] for row in rows)
    if total == 0:
        return None
    return sum(row[hits_key] for row in rows) / total


def aggregate_rows(rows: list[dict]) -> dict[str, Any]:
    return {
        "n_sessions": len(rows),
        "mean_ari": _mean([row["ari"] for row in rows]),
        "mean_f1": _mean([row["f1"] for row in rows]),
        "mean_precision": _mean([row["precision"] for row in rows]),
        "mean_recall": _mean([row["recall"] for row in rows]),
        "pooled_nd_recall": _pooled(rows, "nd_hits", "nd_pairs"),
        "pooled_hn_merge_rate": _pooled(rows, "hn_hits", "hn_pairs"),
        "mean_clusters": _mean([row["n_clusters"] for row in rows]),
        "singleton_share": _mean(
            [row["n_singletons"] / row["n"] for row in rows]
        ),
        "mean_largest_share": _mean([row["largest_share"] for row in rows]),
    }


def build_session_data(
    messages: list[dict],
    vectors: dict[str, np.ndarray],
) -> dict[int, dict[str, Any]]:
    sessions = group_by_session(messages)
    all_ids = [message["id"] for message in messages]
    matrix = np.stack([vectors[message_id] for message_id in all_ids])
    similarity = similarity_matrix(matrix)
    position = {message_id: index for index, message_id in enumerate(all_ids)}

    session_data: dict[int, dict[str, Any]] = {}
    for session, session_messages in sessions.items():
        ids = [message["id"] for message in session_messages]
        indices = [position[message_id] for message_id in ids]
        session_data[session] = {
            "ids": ids,
            "size": len(ids),
            "band": band_of(len(ids)),
            "types": [
                message["labels"]["true_type"] for message in session_messages
            ],
            "topics": [
                message["labels"]["true_topic_id"] for message in session_messages
            ],
            "sim": similarity[np.ix_(indices, indices)],
            "nd_groups": tag_groups(session_messages, "nd_group:"),
            "hn_groups": tag_groups(session_messages, "hn_pair:"),
        }
    return session_data


def fit_type_pca(
    train_messages: list[dict],
    vectors: dict[str, np.ndarray],
    max_components: int,
    seed: int = 42,
) -> dict[str, PCA]:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for message in train_messages:
        by_type[str(message["labels"]["true_type"])].append(message)

    models: dict[str, PCA] = {}
    for message_type, type_messages in by_type.items():
        matrix = np.stack([vectors[message["id"]] for message in type_messages])
        n_components = min(max_components, len(matrix) - 1, matrix.shape[1])
        if n_components < 1:
            continue
        model = PCA(
            n_components=n_components,
            svd_solver="randomized",
            random_state=seed,
        )
        model.fit(matrix)
        models[message_type] = model
    return models


def transform_vectors(
    models: dict[str, PCA],
    messages: list[dict],
    vectors: dict[str, np.ndarray],
    dimension: int,
) -> dict[str, np.ndarray]:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for message in messages:
        by_type[str(message["labels"]["true_type"])].append(message)

    projected: dict[str, np.ndarray] = {}
    for message_type, type_messages in by_type.items():
        model = models.get(message_type)
        if model is None:
            raise ValueError(f"no PCA model for type {message_type!r}")
        if dimension > int(model.n_components_):
            raise ValueError(
                f"dimension {dimension} exceeds available components "
                f"{model.n_components_} for {message_type}"
            )
        matrix = np.stack([vectors[message["id"]] for message in type_messages])
        transformed = model.transform(matrix)[:, :dimension]
        norms = np.linalg.norm(transformed, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        transformed = transformed / norms
        for message, vector in zip(type_messages, transformed, strict=True):
            projected[message["id"]] = vector
    return projected


def _curve(
    rows_by_threshold: dict[float, list[dict]],
    grid: list[float],
) -> list[float]:
    return [
        _mean([row["ari"] for row in rows_by_threshold[tau]]) or 0.0
        for tau in grid
    ]


def _metrics_at(
    rows_by_threshold: dict[float, list[dict]],
    grid: list[float],
    tau: float,
) -> dict[str, Any]:
    index = min(range(len(grid)), key=lambda i: abs(grid[i] - tau))
    return aggregate_rows(rows_by_threshold[grid[index]])


def evaluate_projected(
    messages: list[dict],
    vectors: dict[str, np.ndarray],
    train_ids: list[int],
    test_ids: list[int],
    grid: list[float],
) -> dict[str, Any]:
    session_data = build_session_data(messages, vectors)
    train_rows = evaluate_sessions(session_data, train_ids, grid, algorithm="hac")
    test_rows = evaluate_sessions(session_data, test_ids, grid, algorithm="hac")

    train_curve = _curve(train_rows, grid)
    test_curve = _curve(test_rows, grid)
    tau_train = float(plateau_center(grid, train_curve, 0.01)["mid"])

    return {
        "tau_train": tau_train,
        "train": _metrics_at(train_rows, grid, tau_train),
        "test_at_train_tau": _metrics_at(test_rows, grid, tau_train),
        "test_at_275": _metrics_at(test_rows, grid, 0.275),
        "train_curve": train_curve,
        "test_curve": test_curve,
    }


def run_outer(
    messages: list[dict],
    vectors: dict[str, np.ndarray],
    dimensions: list[int],
    max_components: int,
    seed: int,
    grid: list[float],
) -> dict[str, Any]:
    sizes = {
        session: len(session_messages)
        for session, session_messages in group_by_session(messages).items()
    }
    train_ids, test_ids = stratified_split(sizes, seed=seed)
    train_messages = [
        message for message in messages if int(message["session"]) in set(train_ids)
    ]

    baseline = evaluate_projected(
        messages,
        vectors,
        train_ids,
        test_ids,
        grid,
    )
    models = fit_type_pca(train_messages, vectors, max_components, seed)
    results: dict[str, Any] = {
        "baseline": baseline,
        "dimensions": {},
        "explained_variance": {},
    }
    for dimension in dimensions:
        try:
            projected = transform_vectors(models, messages, vectors, dimension)
        except ValueError:
            continue
        results["dimensions"][str(dimension)] = evaluate_projected(
            messages,
            projected,
            train_ids,
            test_ids,
            grid,
        )
        results["explained_variance"][str(dimension)] = {
            message_type: float(
                np.cumsum(model.explained_variance_ratio_)[dimension - 1]
            )
            for message_type, model in models.items()
            if dimension <= int(model.n_components_)
        }
    return results


def run_cv(
    messages: list[dict],
    vectors: dict[str, np.ndarray],
    dimensions: list[int],
    max_components: int,
    seed: int,
    grid: list[float],
) -> dict[str, Any]:
    sizes = {
        session: len(session_messages)
        for session, session_messages in group_by_session(messages).items()
    }
    folds = band_stratified_folds(sizes, n_folds=N_FOLDS, seed=seed)
    baseline_folds: list[dict[str, Any]] = []
    dimension_folds: dict[str, list[dict[str, Any]]] = {
        str(dimension): [] for dimension in dimensions
    }

    for fold_index, validation_ids in enumerate(folds):
        validation_set = set(validation_ids)
        train_ids = [session for session in sizes if session not in validation_set]
        train_messages = [
            message
            for message in messages
            if int(message["session"]) in set(train_ids)
        ]
        models = fit_type_pca(train_messages, vectors, max_components, seed)
        baseline_folds.append(
            _fold_metrics(
                messages,
                vectors,
                train_ids,
                validation_ids,
                grid,
                fold_index,
            )
        )
        for dimension in dimensions:
            try:
                projected = transform_vectors(
                    models,
                    messages,
                    vectors,
                    dimension,
                )
            except ValueError:
                continue
            dimension_folds[str(dimension)].append(
                _fold_metrics(
                    messages,
                    projected,
                    train_ids,
                    validation_ids,
                    grid,
                    fold_index,
                )
            )

    def summarize(fold_rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_folds": len(fold_rows),
            "val_ari_mean": _mean([row["val_ari"] for row in fold_rows]),
            "tau_values": [row["tau_train"] for row in fold_rows],
            "folds": fold_rows,
        }

    return {
        "baseline": summarize(baseline_folds),
        "dimensions": {
            dimension: summarize(rows)
            for dimension, rows in dimension_folds.items()
            if rows
        },
    }


def _fold_metrics(
    messages: list[dict],
    vectors: dict[str, np.ndarray],
    train_ids: list[int],
    validation_ids: list[int],
    grid: list[float],
    fold_index: int,
) -> dict[str, Any]:
    session_data = build_session_data(messages, vectors)
    train_rows = evaluate_sessions(session_data, train_ids, grid, algorithm="hac")
    validation_rows = evaluate_sessions(
        session_data,
        validation_ids,
        grid,
        algorithm="hac",
    )
    tau_train = float(
        plateau_center(grid, _curve(train_rows, grid), 0.01)["mid"]
    )
    metrics = _metrics_at(validation_rows, grid, tau_train)
    return {
        "fold": fold_index,
        "tau_train": tau_train,
        "val_ari": metrics["mean_ari"],
        "val_f1": metrics["mean_f1"],
        "val_n_clusters": metrics["mean_clusters"],
    }


def _bootstrap_ci(
    values: list[float],
    n: int,
    seed: int,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(n, len(array)))
    means = array[indices].mean(axis=1)
    return (
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def _paired_bootstrap(
    baseline: list[float],
    candidate: list[float],
    n: int,
    seed: int,
) -> dict[str, float]:
    delta = np.asarray(candidate) - np.asarray(baseline)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(n, len(delta)))
    means = delta[indices].mean(axis=1)
    return {
        "mean_delta": float(delta.mean()),
        "p_candidate_better": float(np.mean(means > 0)),
    }


def run_stability(
    messages: list[dict],
    vectors: dict[str, np.ndarray],
    train_ids: list[int],
    test_ids: list[int],
    dimension: int,
    tau: float,
    max_components: int,
    seed: int,
) -> dict[str, Any]:
    train_messages = [
        message for message in messages if int(message["session"]) in set(train_ids)
    ]
    models = fit_type_pca(train_messages, vectors, max_components, seed)
    projected = transform_vectors(models, messages, vectors, dimension)
    session_data = build_session_data(messages, projected)
    baseline_data = build_session_data(messages, vectors)

    projected_aris: list[float] = []
    baseline_aris: list[float] = []
    for session in test_ids:
        projected_row = score_session(
            session_data[session],
            tau,
            algorithm="hac",
        )
        baseline_row = score_session(
            baseline_data[session],
            0.275,
            algorithm="hac",
        )
        projected_aris.append(projected_row["ari"] or 0.0)
        baseline_aris.append(baseline_row["ari"] or 0.0)

    permutation_means: list[float] = []
    for index in range(N_PERMUTATIONS):
        rng = random.Random(seed * 1000 + index)
        values: list[float] = []
        for session in test_ids:
            data = session_data[session]
            order = list(range(len(data["ids"])))
            rng.shuffle(order)
            row = score_session(data, tau, order, algorithm="hac")
            values.append(row["ari"] or 0.0)
        permutation_means.append(float(np.mean(values)))

    low, high = _bootstrap_ci(projected_aris, N_BOOTSTRAP, seed)
    return {
        "dimension": dimension,
        "tau": tau,
        "test_sessions": len(test_ids),
        "mean_ari": float(np.mean(projected_aris)),
        "bootstrap_ci": [low, high],
        "baseline_mean_ari_275": float(np.mean(baseline_aris)),
        "paired_vs_baseline": _paired_bootstrap(
            baseline_aris,
            projected_aris,
            N_BOOTSTRAP,
            seed,
        ),
        "permutation": {
            "n": N_PERMUTATIONS,
            "mean": float(np.mean(permutation_means)),
            "std": float(np.std(permutation_means)),
        },
    }


def _parse_dimensions(value: str) -> list[int]:
    dimensions = [int(item) for item in value.split(",") if item.strip()]
    if not dimensions:
        raise argparse.ArgumentTypeError("expected at least one dimension")
    return dimensions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--cache", type=Path, default=CACHE_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--dimensions",
        type=_parse_dimensions,
        default=list(DEFAULT_DIMENSIONS),
    )
    parser.add_argument("--max-components", type=int, default=DEFAULT_MAX_COMPONENTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grid-step", type=float, default=0.005)
    args = parser.parse_args()

    messages = load_dataset(args.dataset)
    _, _, cache_ids, matrix = load_embedding_cache(args.cache)
    vectors = {
        message_id: vector
        for message_id, vector in zip(
            [message["id"] for message in messages],
            align_vectors(
                [message["id"] for message in messages],
                cache_ids,
                matrix,
            ),
            strict=True,
        )
    }
    grid = [
        round(value, 4)
        for value in np.arange(0.15, 0.65 + args.grid_step / 2, args.grid_step)
    ]

    sizes = {
        session: len(session_messages)
        for session, session_messages in group_by_session(messages).items()
    }
    train_ids, test_ids = stratified_split(sizes, seed=args.seed)
    outer = run_outer(
        messages,
        vectors,
        args.dimensions,
        args.max_components,
        args.seed,
        grid,
    )
    cv = run_cv(
        messages,
        vectors,
        args.dimensions,
        args.max_components,
        args.seed,
        grid,
    )

    dimension_scores = {
        int(dimension): result["val_ari_mean"]
        for dimension, result in cv["dimensions"].items()
        if result["val_ari_mean"] is not None
    }
    if dimension_scores:
        selected_dimension = max(
            dimension_scores,
            key=lambda dimension: (dimension_scores[dimension], -dimension),
        )
        selected = outer["dimensions"].get(str(selected_dimension))
        if selected is None:
            raise RuntimeError("selected dimension missing from outer results")
        stability = run_stability(
            messages,
            vectors,
            train_ids,
            test_ids,
            selected_dimension,
            selected["tau_train"],
            args.max_components,
            args.seed,
        )
    else:
        selected_dimension = None
        stability = None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "outer.json").write_text(
        json.dumps(outer, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "cv.json").write_text(
        json.dumps(cv, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    recommendation = {
        "selected_dimension": selected_dimension,
        "selection_metric": "mean CV validation ARI",
        "seed": args.seed,
        "dimensions": list(args.dimensions),
        "grid": {
            "start": grid[0],
            "stop": grid[-1],
            "step": args.grid_step,
            "n": len(grid),
        },
        "baseline_outer": outer["baseline"],
        "selected_outer": (
            outer["dimensions"].get(str(selected_dimension))
            if selected_dimension is not None
            else None
        ),
        "stability": stability,
    }
    (args.out_dir / "recommendation.json").write_text(
        json.dumps(recommendation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"selected dimension: {selected_dimension}")
    print(f"outputs: {args.out_dir}")


if __name__ == "__main__":
    main()
