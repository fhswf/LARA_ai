"""TDD tests for the sanity gate (Task 8, offline with synthetic embeddings)."""

from __future__ import annotations

import json

import numpy as np

from evaluation.threshold_calibration.scripts.calib_common import (
    save_embedding_cache,
)
from evaluation.threshold_calibration.scripts.sanity_gate import run_sanity_gate


def _synthetic(tmp_path):
    ids = [f"A_s001_m{i:02d}" for i in range(1, 9)]
    texts = [f"text nummer {i}" for i in range(1, 9)]
    messages = []
    for i, (mid, text) in enumerate(zip(ids, texts), start=1):
        topic = 1 if i <= 4 else 2
        notes = ""
        if i <= 3:
            notes = "nd_group:ND_T01_a"
        if i == 4:
            notes = "hn_pair:HN01"
        if i == 5:
            notes = "hn_pair:HN01"
        messages.append(
            {
                "id": mid,
                "session": 1,
                "text": text,
                "labels": {
                    "true_is_spam": False,
                    "true_is_ood": False,
                    "true_is_multi_intent": False,
                    "true_type": "Frage",
                    "true_topic_id": topic,
                    "true_topic_label": f"Thema {topic}",
                },
                "notes": notes,
            }
        )
    rng = np.random.default_rng(7)
    vectors = []
    for i in range(1, 9):
        if i <= 3:
            base = np.array([1.0, 0.02, 0.0])
        elif i == 4:
            base = np.array([0.95, 0.1, 0.0])
        elif i == 5:
            base = np.array([0.5, 0.5, 0.0])
        else:
            base = np.array([0.0, 1.0, 0.02])
        vectors.append(base + rng.normal(0, 0.005, 3))
    cache = tmp_path / "emb.json"
    save_embedding_cache(
        cache, "synthetic", 3, ids, np.asarray(vectors, dtype=np.float32)
    )
    dataset = tmp_path / "ds.json"
    dataset.write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")
    return messages, cache, dataset


def test_report_and_files_created(tmp_path) -> None:
    messages, cache, _ = _synthetic(tmp_path)
    out_dir = tmp_path / "out"
    report = run_sanity_gate(messages, cache, out_dir)
    assert (out_dir / "report.json").exists()
    assert (out_dir / "similarity_overview.png").exists()
    saved = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert saved["status"] in ("ok", "warn", "fail")
    assert "separation" in report
    assert "nd_median_sim" in report
    assert "hn_median_sim" in report
    assert "duplicate_texts" in report


def test_separation_positive_for_separated_topics(tmp_path) -> None:
    messages, cache, _ = _synthetic(tmp_path)
    report = run_sanity_gate(messages, cache, tmp_path / "out")
    assert report["separation"] > 0.08
    assert report["status"] == "ok"


def test_nd_median_above_topic_median(tmp_path) -> None:
    messages, cache, _ = _synthetic(tmp_path)
    report = run_sanity_gate(messages, cache, tmp_path / "out")
    assert report["nd_median_sim"] > report["topic_median_sim"]


def test_duplicate_texts_detected(tmp_path) -> None:
    messages, cache, _ = _synthetic(tmp_path)
    messages[1]["text"] = messages[0]["text"].upper()
    report = run_sanity_gate(messages, cache, tmp_path / "out")
    assert report["duplicate_texts"] >= 1
    assert report["status"] == "fail"


def test_cross_session_reuse_is_not_a_duplicate(tmp_path) -> None:
    messages, cache, _ = _synthetic(tmp_path)
    messages[4]["text"] = messages[0]["text"]
    messages[4]["session"] = 2
    report = run_sanity_gate(messages, cache, tmp_path / "out")
    assert report["duplicate_texts"] == 0
    assert report["reused_texts"] == 1
    assert report["status"] != "fail"


def test_hn_pair_similarity_reported(tmp_path) -> None:
    messages, cache, _ = _synthetic(tmp_path)
    report = run_sanity_gate(messages, cache, tmp_path / "out")
    assert report["hn_pairs"] == 1
    assert 0.0 <= report["hn_median_sim"] <= 1.0


def test_sanity_gate_cli_overrides_paths(tmp_path) -> None:
    from evaluation.threshold_calibration.scripts import sanity_gate as sg

    _, cache, dataset = _synthetic(tmp_path)
    out_dir = tmp_path / "cli_out"
    code = sg.main(
        ["--dataset", str(dataset), "--cache", str(cache), "--out-dir", str(out_dir)]
    )
    assert code == 0
    assert (out_dir / "report.json").exists()
