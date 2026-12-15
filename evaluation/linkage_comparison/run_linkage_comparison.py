"""Offline comparison: HAC complete linkage vs average linkage."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from backend.services.clustering import hac_cluster_by_type
from evaluation.linkage_comparison.scripts.average_linkage import (
    average_linkage_by_type,
)
from evaluation.threshold_calibration.scripts.calib_common import (
    align_vectors,
    cluster_metrics,
    load_dataset,
    load_embedding_cache,
    pairwise_metrics,
    plateau_center,
    similarity_matrix,
    tag_groups,
    threshold_grid,
)
from evaluation.threshold_calibration.scripts.splits import (
    band_stratified_folds,
    stratified_split,
)
from evaluation.threshold_calibration.scripts.stability import paired_bootstrap_p
from evaluation.threshold_calibration.scripts.sweep import band_of

DATASET_A = Path(
    "evaluation/threshold_calibration/embeddings_large/data/datensatz_A.json"
)
CACHE_A = Path(
    "evaluation/threshold_calibration/embeddings_large/data/datensatz_A_embeddings.json"
)
GOLDEN = {
    "bio20": Path("evaluation/golden_run/data/dev/bio20_6topic_dev_org.json"),
    "bio50": Path("evaluation/golden_run/data/dev/bio50_7topic_dev_org.json"),
    "it50": Path("evaluation/golden_run/data/dev/it50_real.json"),
}
GOLDEN_CACHE = Path("evaluation/golden_run/results/offline/embeddings")
OUT_DIR = Path("evaluation/linkage_comparison/results")
SEED = 42
N_FOLDS = 5
PRODUCTION_TAU = 0.275
GRID_START = 0.05
GRID_STOP = 0.65
GRID_STEP = 0.005

Clusterer = Callable[[list[str], np.ndarray, list[str], float], list[list[str]]]


def _mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


def _pooled(rows: list[dict], hits_key: str, pairs_key: str) -> float | None:
    total = sum(row[pairs_key] for row in rows)
    if total == 0:
        return None
    return sum(row[hits_key] for row in rows) / total


def _group_pairs(groups: dict[str, list[str]], cluster_of: dict[str, int]) -> tuple[int, int]:
    hits = total = 0
    for members in groups.values():
        present = [member for member in members if member in cluster_of]
        for index, left in enumerate(present):
            for right in present[index + 1 :]:
                total += 1
                hits += int(cluster_of[left] == cluster_of[right])
    return hits, total


def _score_session(
    data: dict,
    tau: float,
    clusterer: Clusterer,
) -> dict[str, Any]:
    clusters = clusterer(data["ids"], data["sim"], data["types"], tau)
    cluster_of = {
        message_id: cluster_index
        for cluster_index, members in enumerate(clusters)
        for message_id in members
    }
    predicted = [cluster_of[message_id] for message_id in data["ids"]]
    quality = cluster_metrics(data["topics"], predicted)
    pairwise = pairwise_metrics(data["ids"], data["topics"], data["types"], cluster_of)
    cluster_topics: dict[int, set[int]] = defaultdict(set)
    topic_clusters: dict[int, set[int]] = defaultdict(set)
    for message_id, cluster_id in cluster_of.items():
        topic = data["topic_by_id"][message_id]
        cluster_topics[cluster_id].add(topic)
        topic_clusters[topic].add(cluster_id)
    nd_hits, nd_pairs = _group_pairs(data["nd_groups"], cluster_of)
    hn_hits, hn_pairs = _group_pairs(data["hn_groups"], cluster_of)
    correct = sum(
        max(
            sum(data["topic_by_id"][member] == topic for member in members)
            for topic in {data["topic_by_id"][member] for member in members}
        )
        for members in clusters
    )
    return {
        "threshold": tau,
        "n": len(data["ids"]),
        "n_topics": len(set(data["topics"])),
        "n_clusters": len(clusters),
        "n_singletons": sum(len(members) == 1 for members in clusters),
        "ari": quality["ari"],
        "nmi": quality["nmi"],
        "ami": quality["ami"],
        "precision": pairwise["precision"],
        "recall": pairwise["recall"],
        "f1": pairwise["f1"],
        "purity": correct / len(data["ids"]) if data["ids"] else None,
        "split_topic_count": sum(len(ids) > 1 for ids in topic_clusters.values()),
        "mixed_cluster_count": sum(len(topics) > 1 for topics in cluster_topics.values()),
        "nd_hits": nd_hits,
        "nd_pairs": nd_pairs,
        "hn_hits": hn_hits,
        "hn_pairs": hn_pairs,
        "nd_recall": nd_hits / nd_pairs if nd_pairs else None,
        "hn_merge_rate": hn_hits / hn_pairs if hn_pairs else None,
    }


def _aggregate(rows: list[dict]) -> dict:
    return {
        "n_sessions": len(rows),
        "mean_ari": _mean([row["ari"] for row in rows]),
        "mean_f1": _mean([row["f1"] for row in rows]),
        "mean_clusters": _mean([row["n_clusters"] for row in rows]),
        "mean_singletons": _mean([row["n_singletons"] for row in rows]),
        "mean_mixed": _mean([row["mixed_cluster_count"] for row in rows]),
        "mean_split_topics": _mean([row["split_topic_count"] for row in rows]),
        "pooled_nd_recall": _pooled(rows, "nd_hits", "nd_pairs"),
        "pooled_hn_merge_rate": _pooled(rows, "hn_hits", "hn_pairs"),
    }


def _curve(by_tau: dict[float, dict[int, dict]], ids: list[int], grid: list[float]) -> list[float]:
    wanted = set(ids)
    return [
        _mean([row["ari"] for session, row in by_tau[tau].items() if session in wanted])
        or 0.0
        for tau in grid
    ]


def _rows_at(by_tau: dict[float, dict[int, dict]], ids: list[int], tau: float, grid: list[float]) -> list[dict]:
    index = min(range(len(grid)), key=lambda i: abs(grid[i] - tau))
    wanted = set(ids)
    return [row for session, row in by_tau[grid[index]].items() if session in wanted]


def _evaluate_algorithm(
    sessions: dict[int, dict],
    grid: list[float],
    clusterer: Clusterer,
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    rows_by_tau: dict[float, dict[int, dict]] = {}
    for tau in grid:
        rows_by_tau[tau] = {}
        for session_id, data in sessions.items():
            row = _score_session(data, tau, clusterer)
            row["session"] = session_id
            rows_by_tau[tau][session_id] = row
    sizes = {session_id: data["size"] for session_id, data in sessions.items()}
    train_ids, test_ids = stratified_split(sizes, seed=seed)
    tau_train = float(plateau_center(grid, _curve(rows_by_tau, train_ids, grid), 0.01)["mid"])
    test_rows = _rows_at(rows_by_tau, test_ids, tau_train, grid)
    test = _aggregate(test_rows)
    production = _aggregate(_rows_at(rows_by_tau, list(sessions), PRODUCTION_TAU, grid))

    folds = band_stratified_folds(sizes, N_FOLDS, seed)
    fold_rows = []
    for fold_index, val_ids in enumerate(folds):
        val_set = set(val_ids)
        train_fold_ids = [session for session in sessions if session not in val_set]
        tau_fold = float(plateau_center(grid, _curve(rows_by_tau, train_fold_ids, grid), 0.01)["mid"])
        val = _aggregate(_rows_at(rows_by_tau, val_ids, tau_fold, grid))
        fold_rows.append({
            "fold": fold_index,
            "tau": tau_fold,
            "n_train": len(train_fold_ids),
            "n_val": len(val_ids),
            "val_ari": val["mean_ari"],
            "val_f1": val["mean_f1"],
        })

    return {
        "tau_train": tau_train,
        "test_at_tau": test,
        "production_tau_metrics": production,
        "cv_mean_val_ari": _mean([row["val_ari"] for row in fold_rows]),
        "cv_mean_val_f1": _mean([row["val_f1"] for row in fold_rows]),
        "folds": fold_rows,
        "curve": _curve(rows_by_tau, list(sessions), grid),
        "test_session_metrics": [
            {"session": row["session"], "ari": row["ari"], "f1": row["f1"]}
            for row in sorted(test_rows, key=lambda row: row["session"])
        ],
    }


def _build_session_data(
    messages: list[dict],
    vectors: dict[str, np.ndarray],
    *,
    labels: bool,
) -> dict[int, dict]:
    by_session: dict[int, list[dict]] = defaultdict(list)
    for message in messages:
        by_session[int(message["session"])].append(message)
    ids = [str(message["id"]) for message in messages]
    matrix = np.stack([np.asarray(vectors[mid], dtype=np.float32) for mid in ids])
    sim = similarity_matrix(matrix)
    position = {mid: index for index, mid in enumerate(ids)}
    result = {}
    for session_id, session_messages in sorted(by_session.items()):
        sids = [str(message["id"]) for message in session_messages]
        indices = [position[mid] for mid in sids]
        topics = (
            [int(message["labels"]["true_topic_id"]) for message in session_messages]
            if labels
            else [int(message["topic_id"]) for message in session_messages]
        )
        types = (
            [str(message["labels"]["true_type"]) for message in session_messages]
            if labels
            else [str(message["type"]) for message in session_messages]
        )
        result[session_id] = {
            "ids": sids,
            "size": len(sids),
            "band": band_of(len(sids)),
            "types": types,
            "topics": topics,
            "topic_by_id": dict(zip(sids, topics, strict=True)),
            "sim": sim[np.ix_(indices, indices)],
            "nd_groups": tag_groups(session_messages, "nd_group:"),
            "hn_groups": tag_groups(session_messages, "hn_pair:"),
        }
    return result


def _load_datensatz_a() -> dict[int, dict]:
    messages = load_dataset(DATASET_A)
    _, _, cache_ids, matrix = load_embedding_cache(CACHE_A)
    ids = [str(message["id"]) for message in messages]
    aligned = align_vectors(ids, cache_ids, matrix)
    vectors = {mid: aligned[index] for index, mid in enumerate(ids)}
    for message in messages:
        message["session"] = int(message["session"])
        message["type"] = str(message["labels"]["true_type"])
        message["topic_id"] = int(message["labels"]["true_topic_id"])
    return _build_session_data(messages, vectors, labels=True)


def _load_golden(name: str) -> dict[int, dict]:
    raw = json.loads(GOLDEN[name].read_text(encoding="utf-8"))
    messages = [message for message in raw["messages"] if not message["is_spam"]]
    cache_name = f"{raw['session_id']}_openai_text-embedding-3-large.json"
    _, _, cache_ids, matrix = load_embedding_cache(GOLDEN_CACHE / cache_name)
    ids = [str(message["id"]) for message in messages]
    aligned = align_vectors(ids, cache_ids, matrix)
    vectors = {mid: aligned[index] for index, mid in enumerate(ids)}
    for message in messages:
        message["session"] = 1
    return _build_session_data(messages, vectors, labels=False)


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = threshold_grid(GRID_START, GRID_STOP, GRID_STEP)
    sessions = _load_datensatz_a()
    algorithms = {
        "complete": hac_cluster_by_type,
        "average": average_linkage_by_type,
    }
    results = {}
    for name, clusterer in algorithms.items():
        result = _evaluate_algorithm(sessions, grid, clusterer)
        results[name] = result
        print(
            f"{name}: tau={result['tau_train']} cv={result['cv_mean_val_ari']} "
            f"test_ari={result['test_at_tau']['mean_ari']} "
            f"test_f1={result['test_at_tau']['mean_f1']}"
        )

    selected = max(results, key=lambda name: results[name]["cv_mean_val_ari"] or 0.0)
    complete_rows = results["complete"]["test_session_metrics"]
    average_rows = results["average"]["test_session_metrics"]
    assert [row["session"] for row in complete_rows] == [
        row["session"] for row in average_rows
    ]
    p_average_better, mean_delta_ari = paired_bootstrap_p(
        [row["ari"] for row in complete_rows],
        [row["ari"] for row in average_rows],
    )
    paired_bootstrap = {
        "p_average_better": p_average_better,
        "mean_delta_ari": mean_delta_ari,
    }
    golden = {}
    for name in GOLDEN:
        golden[name] = {}
        data = _load_golden(name)
        for algorithm, clusterer in algorithms.items():
            tau = results[algorithm]["tau_train"]
            golden[name][algorithm] = {
                "tau": tau,
                "metrics": _score_session(data[1], tau, clusterer),
            }
        golden[name]["production_complete"] = {
            "tau": PRODUCTION_TAU,
            "metrics": _score_session(data[1], PRODUCTION_TAU, algorithms["complete"]),
        }

    (out_dir / "comparison.json").write_text(
        json.dumps(
            {
                "algorithms": results,
                "paired_bootstrap": paired_bootstrap,
                "selected": selected,
                "golden": golden,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    csv_rows = []
    for algorithm, result in results.items():
        test = result["test_at_tau"]
        csv_rows.append({
            "algorithm": algorithm,
            "tau_train": result["tau_train"],
            "cv_mean_val_ari": result["cv_mean_val_ari"],
            "cv_mean_val_f1": result["cv_mean_val_f1"],
            "test_ari": test["mean_ari"],
            "test_f1": test["mean_f1"],
            "test_clusters": test["mean_clusters"],
            "test_mixed": test["mean_mixed"],
            "test_split": test["mean_split_topics"],
            "test_nd_recall": test["pooled_nd_recall"],
            "test_hn_merge": test["pooled_hn_merge_rate"],
        })
    _write_csv(out_dir / "comparison.csv", csv_rows, list(csv_rows[0]))
    (out_dir / "golden.json").write_text(
        json.dumps(golden, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    fig, axis = plt.subplots(figsize=(9, 5))
    for algorithm, result in results.items():
        axis.plot(grid, result["curve"], label=algorithm)
        axis.axvline(result["tau_train"], linestyle="--", alpha=0.6)
    axis.axvline(PRODUCTION_TAU, color="black", linestyle=":", label="Produktion .275")
    axis.set_xlabel("Threshold τ")
    axis.set_ylabel("Mittlere ARI")
    axis.set_title("Complete vs. Average Linkage auf datensatz_A")
    axis.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "threshold_curves.png", dpi=130)
    plt.close(fig)

    print(f"selected={selected}")
    print(f"outputs={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
