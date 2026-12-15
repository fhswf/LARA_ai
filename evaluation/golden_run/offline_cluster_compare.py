"""Offline comparison of greedy and HAC complete-linkage clustering."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.config import settings
from backend.services.clustering import greedy_cluster_by_type, hac_cluster_by_type
from backend.services.vector_service import embed_batch
from evaluation.golden_run.dataset import load_dataset
from evaluation.threshold_calibration.scripts.calib_common import (
    align_vectors,
    cluster_metrics,
    load_embedding_cache,
    pairwise_metrics,
    save_embedding_cache,
    similarity_matrix,
)

DEFAULT_DATASETS = (
    "evaluation/golden_run/data/dev/bio50_7topic_dev_org.json",
    "evaluation/golden_run/data/dev/bio20_6topic_dev_org.json",
)
DEFAULT_CACHE_DIR = "evaluation/golden_run/results/offline/embeddings"
DEFAULT_OUTPUT_DIR = "evaluation/golden_run/results/offline"


def _cache_path(cache_dir: Path, session_id: str) -> Path:
    model = settings.embedding_model.replace("/", "_")
    return cache_dir / f"{session_id}_{model}.json"


def _load_or_embed(
    data: dict[str, Any], cache_dir: Path
) -> tuple[list[dict[str, Any]], np.ndarray]:
    messages = [
        message
        for message in data.get("messages", [])
        if isinstance(message, dict) and not message.get("is_spam")
    ]
    ids = [str(message["id"]) for message in messages]
    texts = [str(message["text"]) for message in messages]
    cache = _cache_path(cache_dir, str(data["session_id"]))

    if cache.exists():
        model, dimension, cached_ids, matrix = load_embedding_cache(cache)
        if model != settings.embedding_model:
            raise ValueError(
                f"cache model {model!r} does not match {settings.embedding_model!r}"
            )
        if dimension != settings.embedding_dimension:
            raise ValueError(
                f"cache dimension {dimension} does not match "
                f"{settings.embedding_dimension}"
            )
        return messages, align_vectors(ids, cached_ids, matrix)

    matrix = asyncio.run(embed_batch(texts))
    save_embedding_cache(
        cache,
        settings.embedding_model,
        settings.embedding_dimension,
        ids,
        matrix,
    )
    return messages, matrix


def _cluster_of(clusters: list[list[str]]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for cluster_index, members in enumerate(clusters):
        for member in members:
            mapping[member] = cluster_index
    return mapping


def _purity(clusters: list[list[str]], topic_by_id: dict[str, int]) -> float:
    total = 0
    correct = 0
    for members in clusters:
        topics = [topic_by_id[member] for member in members]
        total += len(topics)
        correct += max(topics.count(topic) for topic in set(topics))
    return correct / total if total else 0.0


def _labels(ids: list[str], cluster_of: dict[str, int]) -> list[int]:
    return [cluster_of[message_id] for message_id in ids]


def _topic_details(
    clusters: list[list[str]],
    topic_by_id: dict[str, int],
    topic_labels: dict[int, str],
    type_by_id: dict[str, str],
) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for cluster_index, members in enumerate(clusters):
        topics = sorted({topic_by_id[member] for member in members})
        details.append(
            {
                "cluster": cluster_index,
                "ids": members,
                "size": len(members),
                "topics": topics,
                "topic_labels": [topic_labels[topic] for topic in topics],
                "types": sorted({type_by_id[member] for member in members}),
            }
        )
    return details


def _split_topics(
    clusters: list[list[str]], topic_by_id: dict[str, int]
) -> dict[int, list[int]]:
    clusters_by_topic: dict[int, list[int]] = defaultdict(list)
    for cluster_index, members in enumerate(clusters):
        for topic in {topic_by_id[member] for member in members}:
            clusters_by_topic[topic].append(cluster_index)
    return {
        topic: cluster_ids
        for topic, cluster_ids in sorted(clusters_by_topic.items())
        if len(cluster_ids) > 1
    }


def _mixed_clusters(clusters: list[list[str]], topic_by_id: dict[str, int]) -> list[int]:
    return [
        cluster_index
        for cluster_index, members in enumerate(clusters)
        if len({topic_by_id[member] for member in members}) > 1
    ]


def _partition(clusters: list[list[str]]) -> set[frozenset[str]]:
    return {frozenset(members) for members in clusters}


def _find_live_state(session_id: str) -> Path | None:
    root = Path("evaluation/golden_run/results/dev")
    matches = sorted(root.glob(f"{session_id}_*/final_state.json"))
    return matches[-1] if matches else None


def _live_partition(
    state_path: Path | None, ids: list[str]
) -> set[frozenset[str]] | None:
    if state_path is None or not state_path.exists():
        return None
    state = json.loads(state_path.read_text(encoding="utf-8"))
    cluster_members: dict[int, list[str]] = defaultdict(list)
    wanted = set(ids)
    for message in state.get("all_messages", []):
        dataset_id = message.get("dataset_id")
        cluster_id = message.get("cluster_id")
        if dataset_id in wanted and cluster_id is not None:
            cluster_members[int(cluster_id)].append(str(dataset_id))
    return {frozenset(members) for members in cluster_members.values()}


def _evaluate(
    algorithm: str,
    clusters: list[list[str]],
    ids: list[str],
    true_topics: list[int],
    true_types: list[str],
    topic_by_id: dict[str, int],
    topic_labels: dict[int, str],
    type_by_id: dict[str, str],
) -> dict[str, Any]:
    mapping = _cluster_of(clusters)
    pairwise = pairwise_metrics(ids, true_topics, true_types, mapping)
    quality = cluster_metrics(true_topics, _labels(ids, mapping))
    singleton_ids = [members[0] for members in clusters if len(members) == 1]
    return {
        "algorithm": algorithm,
        "cluster_count": len(clusters),
        "ari": quality["ari"],
        "nmi": quality["nmi"],
        "ami": quality["ami"],
        "pairwise": pairwise,
        "purity": _purity(clusters, topic_by_id),
        "singleton_count": len(singleton_ids),
        "singleton_ids": singleton_ids,
        "split_topics": _split_topics(clusters, topic_by_id),
        "mixed_clusters": _mixed_clusters(clusters, topic_by_id),
        "clusters": _topic_details(clusters, topic_by_id, topic_labels, type_by_id),
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _print_result(result: dict[str, Any]) -> None:
    print(f"\n{result['session_id']}  tau={result['threshold']:.3f}")
    print("algorithm | clusters | ARI   | NMI   | AMI   | P-F1  | purity | singles")
    for name in ("greedy", "hac"):
        metrics = result[name]
        print(
            f"{name:9} | {metrics['cluster_count']:8} | "
            f"{_fmt(metrics['ari'])} | {_fmt(metrics['nmi'])} | "
            f"{_fmt(metrics['ami'])} | "
            f"{_fmt(metrics['pairwise']['f1'])} | "
            f"{_fmt(metrics['purity'])} | {metrics['singleton_count']:7}"
        )
    for name in ("greedy", "hac"):
        metrics = result[name]
        print(
            f"{name}: split={metrics['split_topics']} "
            f"mixed={metrics['mixed_clusters']} "
            f"singletons={metrics['singleton_ids']}"
        )
    live = result["live_greedy_match"]
    if live is not None:
        print(f"greedy matches live partition: {live}")


def compare(dataset_path: Path, cache_dir: Path, threshold: float) -> dict[str, Any]:
    data = load_dataset(dataset_path)
    messages, embeddings = _load_or_embed(data, cache_dir)
    ids = [str(message["id"]) for message in messages]
    true_topics = [int(message["topic_id"]) for message in messages]
    true_types = [str(message["type"]) for message in messages]
    topic_by_id = dict(zip(ids, true_topics, strict=True))
    type_by_id = dict(zip(ids, true_types, strict=True))
    topic_labels = {
        int(topic["id"]): str(topic["label"]) for topic in data.get("topics", [])
    }

    similarity = similarity_matrix(embeddings)
    greedy = greedy_cluster_by_type(ids, similarity, true_types, threshold)
    hac = hac_cluster_by_type(ids, similarity, true_types, threshold)
    greedy_metrics = _evaluate(
        "greedy",
        greedy,
        ids,
        true_topics,
        true_types,
        topic_by_id,
        topic_labels,
        type_by_id,
    )
    hac_metrics = _evaluate(
        "hac",
        hac,
        ids,
        true_topics,
        true_types,
        topic_by_id,
        topic_labels,
        type_by_id,
    )

    live_state = _find_live_state(str(data["session_id"]))
    live = _live_partition(live_state, ids)
    live_match = None if live is None else live == _partition(greedy)
    return {
        "session_id": data["session_id"],
        "dataset": str(dataset_path),
        "threshold": threshold,
        "embedding_model": settings.embedding_model,
        "legitimate_messages": len(ids),
        "true_topic_count": len(topic_labels),
        "greedy": greedy_metrics,
        "hac": hac_metrics,
        "delta": {
            "cluster_count": hac_metrics["cluster_count"] - greedy_metrics["cluster_count"],
            "ari": (
                None
                if hac_metrics["ari"] is None or greedy_metrics["ari"] is None
                else hac_metrics["ari"] - greedy_metrics["ari"]
            ),
            "pairwise_f1": (
                hac_metrics["pairwise"]["f1"] - greedy_metrics["pairwise"]["f1"]
            ),
            "singleton_count": hac_metrics["singleton_count"]
            - greedy_metrics["singleton_count"],
        },
        "live_state": None if live_state is None else str(live_state),
        "live_greedy_match": live_match,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", default=list(DEFAULT_DATASETS))
    parser.add_argument("--threshold", type=float, default=settings.cluster_similarity_threshold)
    parser.add_argument("--cache-dir", type=Path, default=Path(DEFAULT_CACHE_DIR))
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    results = [
        compare(Path(dataset), args.cache_dir, args.threshold)
        for dataset in args.datasets
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = (
        args.output_dir
        / f"cluster_compare_tau{args.threshold:.3f}_{stamp}.json"
    )
    output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for result in results:
        _print_result(result)
    print(f"\nwritten: {output}")


if __name__ == "__main__":
    main()
