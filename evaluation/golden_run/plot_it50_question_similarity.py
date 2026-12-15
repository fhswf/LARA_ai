"""Create the IT50 question cosine-similarity figure for the thesis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "evaluation/golden_run/data/dev/it50_real.json"
DEFAULT_EMBEDDINGS = (
    ROOT
    / "evaluation/golden_run/results/offline/embeddings/"
    "db50_7topic_dev_hard_openai_text-embedding-3-large.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "MA/figures"

TOPIC_SHORT_LABELS = {
    1: "T1 Relationales\nModell",
    2: "T2 SQL/Joins",
    3: "T3\nNormalformen",
    4: "T4 ACID",
    7: "T7\nKlausur",
}
FIGURE_NAME = "it50_question_similarity"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_question_similarity(
    dataset_path: str | Path,
    embeddings_path: str | Path,
) -> dict[str, Any]:
    """Build the ordered IT50 question matrix and its strongest bridges."""
    dataset = _load_json(Path(dataset_path))
    embeddings = _load_json(Path(embeddings_path))
    topic_by_id = {int(topic["id"]): topic for topic in dataset["topics"]}
    vector_by_id = {
        str(message_id): vector
        for message_id, vector in zip(
            embeddings["ids"], embeddings["vectors"], strict=True
        )
    }
    messages = [
        message
        for message in dataset["messages"]
        if not message.get("is_spam") and message.get("type") == "Frage"
    ]
    messages.sort(key=lambda message: (int(message["topic_id"]), message["id"]))

    ids = [str(message["id"]) for message in messages]
    topic_ids = [int(message["topic_id"]) for message in messages]
    vectors = np.asarray([vector_by_id[message_id] for message_id in ids], dtype=float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    matrix = (vectors / norms) @ (vectors / norms).T
    matrix = np.clip(matrix, -1.0, 1.0)

    pairs = []
    for left in range(len(ids)):
        for right in range(left + 1, len(ids)):
            if topic_ids[left] == topic_ids[right]:
                continue
            pairs.append(
                {
                    "left_id": ids[left],
                    "right_id": ids[right],
                    "left_topic": topic_ids[left],
                    "right_topic": topic_ids[right],
                    "similarity": float(matrix[left, right]),
                }
            )
    pairs.sort(key=lambda pair: pair["similarity"], reverse=True)

    return {
        "ids": ids,
        "short_ids": [message_id.rsplit("_", 1)[-1] for message_id in ids],
        "topic_ids": topic_ids,
        "topic_labels": {
            topic_id: str(topic_by_id[topic_id]["label"])
            for topic_id in sorted(set(topic_ids))
        },
        "matrix": matrix,
        "top_cross_topic_pairs": pairs[:3],
    }


def _topic_groups(topic_ids: list[int]) -> list[tuple[int, int, int]]:
    groups: list[tuple[int, int, int]] = []
    start = 0
    for index in range(1, len(topic_ids) + 1):
        if index == len(topic_ids) or topic_ids[index] != topic_ids[start]:
            groups.append((topic_ids[start], start, index))
            start = index
    return groups


def plot_question_similarity(
    payload: dict[str, Any],
    pdf_path: str | Path,
    png_path: str | Path,
) -> None:
    """Render the sorted question similarity matrix as PDF and PNG."""
    matrix = np.asarray(payload["matrix"], dtype=float)
    ids = list(payload["ids"])
    short_ids = list(payload["short_ids"])
    topic_ids = list(payload["topic_ids"])
    count = len(ids)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )
    figure, axis = plt.subplots(figsize=(9.8, 9.8))
    image = axis.imshow(
        matrix,
        cmap="viridis",
        vmin=0.10,
        vmax=0.75,
        interpolation="nearest",
        aspect="equal",
    )

    axis.set_xticks(range(count))
    axis.set_yticks(range(count))
    axis.set_xticklabels(short_ids, rotation=90, fontsize=6.2)
    axis.set_yticklabels(short_ids, fontsize=6.2)
    axis.tick_params(axis="both", length=2, pad=2)
    axis.set_xlim(-0.5, count - 0.5)
    axis.set_ylim(count - 0.5, -0.5)

    groups = _topic_groups(topic_ids)
    for topic_id, start, end in groups:
        if start > 0:
            axis.axhline(start - 0.5, color="white", linewidth=0.9, alpha=0.8)
            axis.axvline(start - 0.5, color="white", linewidth=0.9, alpha=0.8)
        center = (start + end - 1) / 2
        axis.text(
            center,
            1.015,
            TOPIC_SHORT_LABELS.get(topic_id, f"T{topic_id}"),
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            linespacing=0.95,
        )

    index_by_id = {message_id: index for index, message_id in enumerate(ids)}
    for pair in payload["top_cross_topic_pairs"]:
        row = index_by_id[pair["left_id"]]
        column = index_by_id[pair["right_id"]]
        axis.add_patch(
            Rectangle(
                (column - 0.5, row - 0.5),
                1,
                1,
                fill=False,
                edgecolor="#ff4d4d",
                linewidth=1.4,
            )
        )
        axis.text(
            column,
            row,
            f"{pair['similarity']:.2f}",
            ha="center",
            va="center",
            fontsize=5.2,
            color="#1b1b1b",
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.72,
            },
        )

    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.035)
    colorbar.set_label("Kosinus-Ähnlichkeit", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)
    colorbar.set_ticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])

    axis.set_xlabel("IT50-Fragen, sortiert nach Gold-Topic", fontsize=8, labelpad=8)
    axis.set_ylabel("IT50-Fragen, sortiert nach Gold-Topic", fontsize=8, labelpad=8)
    figure.subplots_adjust(left=0.16, right=0.86, top=0.82, bottom=0.18)

    pdf_path = Path(pdf_path)
    png_path = Path(png_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    figure.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create the IT50 question cosine-similarity figure."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_question_similarity(args.dataset, args.embeddings)
    plot_question_similarity(
        payload,
        args.output_dir / f"{FIGURE_NAME}.pdf",
        args.output_dir / f"{FIGURE_NAME}.png",
    )
    print(f"Created: {args.output_dir / f'{FIGURE_NAME}.pdf'}")
    print(f"Created: {args.output_dir / f'{FIGURE_NAME}.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
