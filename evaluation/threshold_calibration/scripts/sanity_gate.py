#!/usr/bin/env python3
"""Sanity-Gate für die Embedding-Qualität von datensatz_A.

Prüft Intra-Session-Duplikate (hart), Cross-Session-Wiederverwendung (Info),
intra/inter-Topic-Similarity, ND-Gruppen- vs. Topic-Median,
HN-Paar-Similarity, Topic-Zentroide und den Anteil nahe am Zentroid.
Schreibt ``report.json`` + ``similarity_overview.png`` (Warnung statt Abbruch,
außer bei Intra-Session-Duplikaten).

Usage:
    uv run python -m evaluation.threshold_calibration.scripts.sanity_gate
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from evaluation.threshold_calibration.scripts.calib_common import (
    align_vectors,
    load_dataset,
    load_embedding_cache,
    similarity_matrix,
    tag_groups,
)
from evaluation.threshold_calibration.scripts.check_topic_file import _norm

CAL_DIR = Path(__file__).resolve().parents[1]
SMALL_DIR = CAL_DIR / "embeddings_small"
DATASET_PATH = SMALL_DIR / "data" / "datensatz_A.json"
CACHE_PATH = SMALL_DIR / "data" / "datensatz_A_embeddings.json"
OUT_DIR = SMALL_DIR / "results" / "sanity_gate"

CENTROID_SHARE = 0.35
SEPARATION_MIN = 0.08


def _median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def run_sanity_gate(messages: list[dict], cache_path: Path, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = [m["id"] for m in messages]
    texts = [m["text"] for m in messages]
    types = [m["labels"]["true_type"] for m in messages]
    topics = [m["labels"]["true_topic_id"] for m in messages]

    _, _, cache_ids, matrix = load_embedding_cache(cache_path)
    vectors = align_vectors(ids, cache_ids, matrix)
    sim = similarity_matrix(vectors)

    norm_counts = Counter(_norm(t) for t in texts)
    reused_texts = sum(1 for c in norm_counts.values() if c > 1)
    max_reuse = max(norm_counts.values(), default=0)
    seen_by_session: dict[int, set[str]] = {}
    duplicate_texts = 0
    for message in messages:
        seen = seen_by_session.setdefault(int(message["session"]), set())
        key = _norm(message["text"])
        if key in seen:
            duplicate_texts += 1
        seen.add(key)

    index_of = {mid: i for i, mid in enumerate(ids)}
    nd_groups = tag_groups(messages, "nd_group:")
    hn_groups = tag_groups(messages, "hn_pair:")

    special_pairs: set[tuple[int, int]] = set()
    nd_pair_sims: list[float] = []
    hn_pair_sims: list[float] = []
    for groups, sink in ((nd_groups, nd_pair_sims), (hn_groups, hn_pair_sims)):
        for members in groups.values():
            idxs = sorted(index_of[m] for m in members if m in index_of)
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    pair = (idxs[a], idxs[b])
                    special_pairs.add(pair)
                    sink.append(float(sim[pair[0], pair[1]]))

    intra: list[float] = []
    inter: list[float] = []
    n = len(ids)
    for i in range(n):
        for j in range(i + 1, n):
            if types[i] != types[j] or (i, j) in special_pairs:
                continue
            (intra if topics[i] == topics[j] else inter).append(float(sim[i, j]))
    same_type = intra + inter

    topic_median = _median(same_type)
    intra_median = _median(intra)
    inter_median = _median(inter)
    separation = (intra_median or 0.0) - (inter_median or 0.0)

    norms = np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9, None)
    normalized = vectors / norms
    topic_ids = sorted(set(topics))
    centroids: dict[int, np.ndarray] = {}
    for topic in topic_ids:
        members = normalized[[k for k in range(n) if topics[k] == topic]]
        centroid = members.mean(axis=0)
        centroids[topic] = centroid / max(float(np.linalg.norm(centroid)), 1e-9)
    shares = [
        float((normalized[[k for k in range(n) if topics[k] == topic]] @ centroids[topic] >= CENTROID_SHARE).mean())
        for topic in topic_ids
    ]
    centroid_share = float(np.mean(shares)) if shares else 0.0
    top5 = sorted(
        (
            {
                "topic_a": topic_a,
                "topic_b": topic_b,
                "sim": round(float(centroids[topic_a] @ centroids[topic_b]), 4),
            }
            for a, topic_a in enumerate(topic_ids)
            for topic_b in topic_ids[a + 1 :]
        ),
        key=lambda d: -d["sim"],
    )[:5]

    nd_median = _median(nd_pair_sims)
    hn_median = _median(hn_pair_sims)

    warnings: list[str] = []
    status = "ok"
    if duplicate_texts:
        status = "fail"
        warnings.append(f"{duplicate_texts} doppelte Texte innerhalb einer Session")
    if separation < SEPARATION_MIN:
        status = "fail"
        warnings.append(f"Separation {separation:.4f} < {SEPARATION_MIN}")
    if nd_median is not None and topic_median is not None and nd_median < topic_median:
        if status == "ok":
            status = "warn"
        warnings.append("ND-Median unter Topic-Median")

    report = {
        "status": status,
        "warnings": warnings,
        "n_messages": n,
        "n_topics": len(topic_ids),
        "duplicate_texts": duplicate_texts,
        "reused_texts": reused_texts,
        "max_reuse": max_reuse,
        "same_type_pairs": len(same_type),
        "intra_median_sim": round(intra_median, 4) if intra_median is not None else None,
        "inter_median_sim": round(inter_median, 4) if inter_median is not None else None,
        "separation": round(separation, 4),
        "topic_median_sim": round(topic_median, 4) if topic_median is not None else None,
        "nd_median_sim": round(nd_median, 4) if nd_median is not None else None,
        "hn_median_sim": round(hn_median, 4) if hn_median is not None else None,
        "nd_groups": len(nd_groups),
        "hn_pairs": len(hn_groups),
        "centroid_share_ge_035": round(centroid_share, 4),
        "topic_centroid_top5": top5,
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(same_type, bins=40, alpha=0.7, label="same-type pairs")
    if nd_pair_sims:
        ax.axvline(
            statistics.median(nd_pair_sims), color="g", linestyle="--", label="ND median"
        )
    if hn_pair_sims:
        ax.axvline(
            statistics.median(hn_pair_sims), color="r", linestyle="--", label="HN median"
        )
    ax.set_xlabel("cosine similarity")
    ax.set_ylabel("pairs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "similarity_overview.png", dpi=120)
    plt.close(fig)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    dataset = args.dataset or DATASET_PATH
    cache = args.cache or CACHE_PATH
    out_dir = args.out_dir or OUT_DIR

    if not cache.exists():
        print(f"❌ {cache} fehlt — zuerst embed_and_cache ausführen")
        return 1
    messages = load_dataset(dataset)
    report = run_sanity_gate(messages, cache, out_dir)
    for warning in report["warnings"]:
        print(f"  ⚠ {warning}")
    print(
        f"  status: {report['status']} — separation={report['separation']}, "
        f"nd_median={report['nd_median_sim']}, hn_median={report['hn_median_sim']}"
    )
    print(f"  Report: {out_dir / 'report.json'}")
    return 1 if report["duplicate_texts"] else 0


if __name__ == "__main__":
    sys.exit(main())
