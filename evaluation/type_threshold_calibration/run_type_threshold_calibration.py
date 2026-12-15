"""Offline calibration of separate HAC thresholds for Frage and Kommentar.

This is an evaluation-only script. It does not modify production clustering,
configuration, or the database. It uses the existing datensatz_A embeddings.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from backend.services.clustering import hac_cluster
from evaluation.threshold_calibration.scripts.calib_common import (
    align_vectors,
    cluster_metrics,
    group_by_session,
    load_dataset,
    load_embedding_cache,
    pairwise_metrics,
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
OUT_DIR = Path("evaluation/type_threshold_calibration/results")
TYPES = ("Frage", "Kommentar")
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
            [row["n_singletons"] / row["n"] for row in rows if row["n"]]
        ),
        "mean_largest_share": _mean([row["largest_share"] for row in rows]),
    }


def _group_pair_counts(
    groups: dict[str, list[str]],
    cluster_of: dict[str, int],
) -> tuple[int, int]:
    hits = total = 0
    for members in groups.values():
        present = [member for member in members if member in cluster_of]
        for left in range(len(present)):
            for right in range(left + 1, len(present)):
                total += 1
                hits += int(
                    cluster_of[present[left]] == cluster_of[present[right]]
                )
    return hits, total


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


def cluster_with_type_thresholds(
    ids: list[str],
    similarity: np.ndarray,
    types: list[str],
    thresholds: dict[str, float],
) -> dict[str, int]:
    clusters: list[list[str]] = []
    for message_type in TYPES:
        members = [
            index for index, value in enumerate(types) if value == message_type
        ]
        if not members:
            continue
        sub_ids = [ids[index] for index in members]
        sub_similarity = similarity[np.ix_(members, members)]
        clusters.extend(
            hac_cluster(
                sub_ids,
                sub_similarity,
                thresholds[message_type],
            )
        )

    cluster_of: dict[str, int] = {}
    for cluster_index, members in enumerate(clusters):
        for member in members:
            cluster_of[member] = cluster_index
    for index, message_id in enumerate(ids):
        if message_id not in cluster_of:
            cluster_of[message_id] = -(index + 1)
    return cluster_of


def _type_metrics(
    ids: list[str],
    topics: list[int],
    types: list[str],
    cluster_of: dict[str, int],
    message_type: str,
) -> dict[str, Any]:
    selected = [
        index for index, value in enumerate(types) if value == message_type
    ]
    if not selected:
        return {
            f"{message_type.lower()}_ari": None,
            f"{message_type.lower()}_f1": None,
            f"{message_type.lower()}_n_clusters": 0,
        }
    selected_ids = [ids[index] for index in selected]
    selected_topics = [topics[index] for index in selected]
    selected_types = [types[index] for index in selected]
    predicted = [cluster_of[message_id] for message_id in selected_ids]
    quality = cluster_metrics(selected_topics, predicted)
    pairwise = pairwise_metrics(
        selected_ids,
        selected_topics,
        selected_types,
        cluster_of,
    )
    prefix = message_type.lower()
    return {
        f"{prefix}_ari": quality["ari"],
        f"{prefix}_f1": pairwise["f1"],
        f"{prefix}_n_clusters": len(set(predicted)),
    }


def score_session_type_thresholds(
    session_data: dict[str, Any],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    ids = list(session_data["ids"])
    topics = list(session_data["topics"])
    types = list(session_data["types"])
    cluster_of = cluster_with_type_thresholds(
        ids,
        session_data["sim"],
        types,
        thresholds,
    )
    predicted = [cluster_of[message_id] for message_id in ids]
    quality = cluster_metrics(topics, predicted)
    pairwise = pairwise_metrics(ids, topics, types, cluster_of)
    counts = Counter(predicted)
    nd_hits, nd_pairs = _group_pair_counts(
        session_data["nd_groups"],
        cluster_of,
    )
    hn_hits, hn_pairs = _group_pair_counts(
        session_data["hn_groups"],
        cluster_of,
    )
    row: dict[str, Any] = {
        "size": session_data["size"],
        "band": session_data["band"],
        "n": session_data["size"],
        "n_topics": len(set(topics)),
        "n_clusters": len(counts),
        "n_singletons": sum(1 for count in counts.values() if count == 1),
        "largest_share": max(counts.values()) / session_data["size"],
        "ari": quality["ari"],
        "nmi": quality["nmi"],
        "ami": quality["ami"],
        "precision": pairwise["precision"],
        "recall": pairwise["recall"],
        "f1": pairwise["f1"],
        "nd_hits": nd_hits,
        "nd_pairs": nd_pairs,
        "hn_hits": hn_hits,
        "hn_pairs": hn_pairs,
    }
    for message_type in TYPES:
        row.update(
            _type_metrics(
                ids,
                topics,
                types,
                cluster_of,
                message_type,
            )
        )
    return row


def score_type_session(
    session_data: dict[str, Any],
    message_type: str,
    threshold: float,
) -> dict[str, Any]:
    selected = [
        index
        for index, value in enumerate(session_data["types"])
        if value == message_type
    ]
    ids = [session_data["ids"][index] for index in selected]
    topics = [session_data["topics"][index] for index in selected]
    types = [session_data["types"][index] for index in selected]
    similarity = session_data["sim"][np.ix_(selected, selected)]
    clusters = hac_cluster(ids, similarity, threshold)
    cluster_of = {
        member: cluster_index
        for cluster_index, members in enumerate(clusters)
        for member in members
    }
    quality = cluster_metrics(topics, [cluster_of[message_id] for message_id in ids])
    pairwise = pairwise_metrics(ids, topics, types, cluster_of)
    counts = Counter(cluster_of.values())
    nd_groups = {
        key: [member for member in members if member in cluster_of]
        for key, members in session_data["nd_groups"].items()
    }
    hn_groups = {
        key: [member for member in members if member in cluster_of]
        for key, members in session_data["hn_groups"].items()
    }
    nd_hits, nd_pairs = _group_pair_counts(nd_groups, cluster_of)
    hn_hits, hn_pairs = _group_pair_counts(hn_groups, cluster_of)
    return {
        "size": len(ids),
        "band": session_data["band"],
        "n": len(ids),
        "n_topics": len(set(topics)),
        "n_clusters": len(counts),
        "n_singletons": sum(1 for count in counts.values() if count == 1),
        "largest_share": max(counts.values()) / len(ids) if ids else 0.0,
        "ari": quality["ari"],
        "nmi": quality["nmi"],
        "ami": quality["ami"],
        "precision": pairwise["precision"],
        "recall": pairwise["recall"],
        "f1": pairwise["f1"],
        "nd_hits": nd_hits,
        "nd_pairs": nd_pairs,
        "hn_hits": hn_hits,
        "hn_pairs": hn_pairs,
    }


def evaluate_type_sweep(
    session_data: dict[int, dict[str, Any]],
    session_ids: list[int],
    message_type: str,
    grid: list[float],
) -> dict[float, list[dict[str, Any]]]:
    rows_by_threshold: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for threshold in grid:
        for session in session_ids:
            row = score_type_session(
                session_data[session],
                message_type,
                threshold,
            )
            row["threshold"] = threshold
            row["session"] = session
            rows_by_threshold[threshold].append(row)
    return dict(rows_by_threshold)


def _curve(
    rows_by_threshold: dict[float, list[dict[str, Any]]],
    grid: list[float],
) -> list[float]:
    return [
        _mean([row["ari"] for row in rows_by_threshold[threshold]]) or 0.0
        for threshold in grid
    ]


def _select_tau(
    grid: list[float],
    rows_by_threshold: dict[float, list[dict[str, Any]]],
) -> float:
    return float(plateau_center(grid, _curve(rows_by_threshold, grid), 0.01)["mid"])


def _combined_rows(
    session_data: dict[int, dict[str, Any]],
    session_ids: list[int],
    thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    return [
        score_session_type_thresholds(session_data[session], thresholds)
        for session in session_ids
    ]


def _global_rows(
    session_data: dict[int, dict[str, Any]],
    session_ids: list[int],
    threshold: float,
) -> list[dict[str, Any]]:
    return [
        score_session(session_data[session], threshold, algorithm="hac")
        for session in session_ids
    ]


def run_outer(
    messages: list[dict],
    vectors: dict[str, np.ndarray],
    grid: list[float],
    seed: int,
) -> dict[str, Any]:
    session_data = build_session_data(messages, vectors)
    sizes = {
        session: data["size"] for session, data in session_data.items()
    }
    train_ids, test_ids = stratified_split(sizes, seed=seed)

    train_sweeps = {
        message_type: evaluate_type_sweep(
            session_data,
            train_ids,
            message_type,
            grid,
        )
        for message_type in TYPES
    }
    taus = {
        message_type: _select_tau(grid, train_sweeps[message_type])
        for message_type in TYPES
    }

    global_rows = evaluate_sessions(
        session_data,
        list(session_data),
        grid,
        algorithm="hac",
    )
    global_train_curve = [
        _mean([row["ari"] for row in global_rows[threshold]]) or 0.0
        for threshold in grid
    ]
    global_tau = float(
        plateau_center(grid, global_train_curve, 0.01)["mid"]
    )

    return {
        "n_train_sessions": len(train_ids),
        "n_test_sessions": len(test_ids),
        "selected_thresholds": taus,
        "global_tau_train": global_tau,
        "sweeps": {
            message_type: {
                "train": train_sweeps[message_type],
            }
            for message_type in TYPES
        },
        "train_rows": {
            "global_275": _global_rows(session_data, train_ids, 0.275),
            "global_train_tau": _global_rows(session_data, train_ids, global_tau),
            "separate": _combined_rows(session_data, train_ids, taus),
        },
        "test_rows": {
            "global_275": _global_rows(session_data, test_ids, 0.275),
            "global_train_tau": _global_rows(session_data, test_ids, global_tau),
            "separate": _combined_rows(session_data, test_ids, taus),
        },
    }


def run_cv(
    messages: list[dict],
    vectors: dict[str, np.ndarray],
    grid: list[float],
    seed: int,
) -> dict[str, Any]:
    session_data = build_session_data(messages, vectors)
    sizes = {
        session: data["size"] for session, data in session_data.items()
    }
    folds = band_stratified_folds(sizes, n_folds=N_FOLDS, seed=seed)
    fold_rows: list[dict[str, Any]] = []

    for fold_index, validation_ids in enumerate(folds):
        validation_set = set(validation_ids)
        train_ids = [
            session for session in session_data if session not in validation_set
        ]
        taus: dict[str, float] = {}
        for message_type in TYPES:
            rows = evaluate_type_sweep(
                session_data,
                train_ids,
                message_type,
                grid,
            )
            taus[message_type] = _select_tau(grid, rows)
        separate = _combined_rows(session_data, validation_ids, taus)
        global_rows = _global_rows(session_data, validation_ids, 0.275)
        fold_rows.append(
            {
                "fold": fold_index,
                "n_train_sessions": len(train_ids),
                "n_validation_sessions": len(validation_ids),
                "tau_frage": taus["Frage"],
                "tau_kommentar": taus["Kommentar"],
                "separate": aggregate_rows(separate),
                "global_275": aggregate_rows(global_rows),
            }
        )
    return {"folds": fold_rows}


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


def _permute_session(
    session_data: dict[str, Any],
    rng: random.Random,
) -> dict[str, Any]:
    order = list(range(len(session_data["ids"])))
    rng.shuffle(order)
    return {
        **session_data,
        "ids": [session_data["ids"][index] for index in order],
        "types": [session_data["types"][index] for index in order],
        "topics": [session_data["topics"][index] for index in order],
        "sim": session_data["sim"][np.ix_(order, order)],
    }


def run_stability(
    messages: list[dict],
    vectors: dict[str, np.ndarray],
    thresholds: dict[str, float],
    seed: int,
) -> dict[str, Any]:
    session_data = build_session_data(messages, vectors)
    sizes = {
        session: data["size"] for session, data in session_data.items()
    }
    _train_ids, test_ids = stratified_split(sizes, seed=seed)
    separate = _combined_rows(session_data, test_ids, thresholds)
    baseline = _global_rows(session_data, test_ids, 0.275)
    candidate_aris = [row["ari"] or 0.0 for row in separate]
    baseline_aris = [row["ari"] or 0.0 for row in baseline]
    low, high = _bootstrap_ci(candidate_aris, N_BOOTSTRAP, seed)

    permutation_means: list[float] = []
    for index in range(N_PERMUTATIONS):
        rng = random.Random(seed * 1000 + index)
        values = [
            score_session_type_thresholds(
                _permute_session(session_data[session], rng),
                thresholds,
            )["ari"]
            or 0.0
            for session in test_ids
        ]
        permutation_means.append(float(np.mean(values)))

    return {
        "selected_thresholds": thresholds,
        "test_sessions": len(test_ids),
        "separate_mean_ari": float(np.mean(candidate_aris)),
        "bootstrap_ci": [low, high],
        "baseline_mean_ari_275": float(np.mean(baseline_aris)),
        "paired_vs_baseline": _paired_bootstrap(
            baseline_aris,
            candidate_aris,
            N_BOOTSTRAP,
            seed,
        ),
        "permutation": {
            "n": N_PERMUTATIONS,
            "mean": float(np.mean(permutation_means)),
            "std": float(np.std(permutation_means)),
        },
    }


def _write_sweep(
    path: Path,
    rows_by_threshold: dict[float, list[dict[str, Any]]],
    scope: str,
) -> None:
    rows = [
        {"scope": scope, **row}
        for threshold in sorted(rows_by_threshold)
        for row in rows_by_threshold[threshold]
    ]
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--cache", type=Path, default=CACHE_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grid-step", type=float, default=0.005)
    args = parser.parse_args()

    messages = load_dataset(args.dataset)
    _, _, cache_ids, matrix = load_embedding_cache(args.cache)
    aligned = align_vectors(
        [message["id"] for message in messages],
        cache_ids,
        matrix,
    )
    vectors = {
        message["id"]: vector
        for message, vector in zip(messages, aligned, strict=True)
    }
    grid = [
        round(value, 4)
        for value in np.arange(0.15, 0.65 + args.grid_step / 2, args.grid_step)
    ]

    outer = run_outer(messages, vectors, grid, args.seed)
    cv = run_cv(messages, vectors, grid, args.seed)
    thresholds = outer["selected_thresholds"]
    stability = run_stability(messages, vectors, thresholds, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for message_type in TYPES:
        _write_sweep(
            args.out_dir / f"sweep_{message_type.lower()}.csv",
            outer["sweeps"][message_type]["train"],
            "train",
        )
    (args.out_dir / "outer.json").write_text(
        json.dumps(
            {
                **outer,
                "train_aggregates": {
                    key: aggregate_rows(rows)
                    for key, rows in outer["train_rows"].items()
                },
                "test_aggregates": {
                    key: aggregate_rows(rows)
                    for key, rows in outer["test_rows"].items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "cv.json").write_text(
        json.dumps(cv, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "recommendation.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "selected_thresholds": thresholds,
                "global_tau_train": outer["global_tau_train"],
                "train": {
                    key: aggregate_rows(rows)
                    for key, rows in outer["train_rows"].items()
                },
                "test": {
                    key: aggregate_rows(rows)
                    for key, rows in outer["test_rows"].items()
                },
                "cv": cv,
                "stability": stability,
                "grid": {
                    "start": grid[0],
                    "stop": grid[-1],
                    "step": args.grid_step,
                    "n": len(grid),
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "stability.json").write_text(
        json.dumps(stability, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"selected thresholds: {thresholds}")
    print(f"outputs: {args.out_dir}")


if __name__ == "__main__":
    main()
