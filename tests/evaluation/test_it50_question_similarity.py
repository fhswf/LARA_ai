"""Tests for the IT50 question cosine-similarity figure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from evaluation.golden_run.plot_it50_question_similarity import (
    build_question_similarity,
    plot_question_similarity,
)

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evaluation/golden_run/data/dev/it50_real.json"
EMBEDDINGS = (
    ROOT
    / "evaluation/golden_run/results/offline/embeddings/"
    "db50_7topic_dev_hard_openai_text-embedding-3-large.json"
)


def test_build_question_similarity_filters_and_orders_it50_questions() -> None:
    payload = build_question_similarity(DATASET, EMBEDDINGS)

    assert payload["ids"][:6] == [
        "DB50T_001",
        "DB50T_002",
        "DB50T_006",
        "DB50T_011",
        "DB50T_016",
        "DB50T_021",
    ]
    assert payload["topic_ids"] == (
        [1] * 6 + [2] * 6 + [3] * 5 + [4] * 6 + [7] * 6
    )
    assert len(payload["ids"]) == 29
    assert payload["matrix"].shape == (29, 29)
    assert payload["short_ids"][0] == "001"


def test_question_similarity_matrix_is_symmetric_with_unit_diagonal() -> None:
    payload = build_question_similarity(DATASET, EMBEDDINGS)
    matrix = payload["matrix"]

    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1.0)


def test_top_cross_topic_pairs_match_the_reported_bridge_pairs() -> None:
    payload = build_question_similarity(DATASET, EMBEDDINGS)
    pairs = payload["top_cross_topic_pairs"]

    assert [
        (pair["left_id"], pair["right_id"]) for pair in pairs[:3]
    ] == [
        ("DB50T_001", "DB50T_023"),
        ("DB50T_016", "DB50T_027"),
        ("DB50T_021", "DB50T_023"),
    ]
    assert pairs[0]["similarity"] == pytest.approx(0.5941, abs=1e-4)


def test_plot_writes_pdf_and_png(tmp_path: Path) -> None:
    payload = build_question_similarity(DATASET, EMBEDDINGS)
    pdf_path = tmp_path / "it50_question_similarity.pdf"
    png_path = tmp_path / "it50_question_similarity.png"

    plot_question_similarity(payload, pdf_path, png_path)

    assert pdf_path.exists()
    assert png_path.exists()
    assert pdf_path.stat().st_size > 0
    assert png_path.stat().st_size > 0
