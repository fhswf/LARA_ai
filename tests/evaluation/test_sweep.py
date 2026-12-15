"""TDD tests for the threshold sweep (Task 9, offline with synthetic data)."""

from __future__ import annotations

import json

import numpy as np

from evaluation.threshold_calibration.scripts.calib_common import (
    THRESHOLD_GRID,
    save_embedding_cache,
)
from evaluation.threshold_calibration.scripts.sweep import select_tau_star, sweep


def _mini_dataset(tmp_path):
    specs = [
        (1, [(1, "Frage"), (1, "Frage"), (1, "Frage"), (2, "Frage"), (2, "Frage"), (2, "Frage")]),
        (2, [(1, "Kommentar"), (1, "Kommentar"), (1, "Kommentar"), (2, "Kommentar"), (2, "Kommentar"), (2, "Kommentar")]),
    ]
    messages = []
    vectors = []
    base = {1: np.array([1.0, 0.0, 0.0]), 2: np.array([0.0, 1.0, 0.0])}
    rng = np.random.default_rng(3)
    for session, spec in specs:
        for pos, (topic, type_) in enumerate(spec, start=1):
            mid = f"A_s{session:03d}_m{pos:02d}"
            messages.append(
                {
                    "id": mid,
                    "session": session,
                    "text": f"text {mid}",
                    "labels": {
                        "true_is_spam": False,
                        "true_is_ood": False,
                        "true_is_multi_intent": False,
                        "true_type": type_,
                        "true_topic_id": topic,
                        "true_topic_label": f"Thema {topic}",
                    },
                    "notes": "",
                }
            )
            vectors.append(base[topic] + rng.normal(0, 0.01, 3))
    cache = tmp_path / "emb.json"
    save_embedding_cache(
        cache,
        "synthetic",
        3,
        [m["id"] for m in messages],
        np.asarray(vectors, dtype=np.float32),
    )
    return messages, cache


def test_select_tau_star_on_known_plateau() -> None:
    thresholds = [round(0.2 + 0.01 * i, 4) for i in range(11)]
    values = [0.1, 0.2, 0.5, 0.9, 0.9, 0.9, 0.4, 0.2, 0.1, 0.05, 0.0]
    sel = select_tau_star(thresholds, values, eps=0.01)
    assert sel["start"] == 0.23
    assert sel["end"] == 0.25
    assert sel["mid"] == 0.24
    assert sel["peak_value"] == 0.9


def test_sweep_smoke_writes_all_outputs(tmp_path) -> None:
    messages, cache = _mini_dataset(tmp_path)
    out_dir = tmp_path / "sweep"
    sweep(messages, cache, out_dir)
    for name in (
        "sweep_per_session.csv",
        "sweep_aggregates.csv",
        "selection.json",
        "recommendation.json",
        "metrics_vs_threshold.png",
        "ari_by_size.png",
        "clusters_vs_threshold.png",
        "nd_hn_vs_threshold.png",
    ):
        assert (out_dir / name).exists(), name
    rec = json.loads((out_dir / "recommendation.json").read_text(encoding="utf-8"))
    assert rec["tau_star"] in THRESHOLD_GRID
    assert rec["n_sessions"] == 2


def test_pairwise_f1_perfect_for_separated_topics(tmp_path) -> None:
    messages, cache = _mini_dataset(tmp_path)
    out_dir = tmp_path / "sweep"
    sweep(messages, cache, out_dir)
    best = 0.0
    lines = (out_dir / "sweep_aggregates.csv").read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    f1_col = header.index("mean_f1")
    scope_col = header.index("scope")
    for line in lines[1:]:
        fields = line.split(",")
        if fields[scope_col] == "uniform":
            best = max(best, float(fields[f1_col]))
    assert best == 1.0


def test_sweep_smoke_hac_algorithm(tmp_path) -> None:
    messages, cache = _mini_dataset(tmp_path)
    out_dir = tmp_path / "sweep_hac"
    sweep(messages, cache, out_dir, grid=[0.3, 0.4], algorithm="hac")
    rec = json.loads((out_dir / "recommendation.json").read_text(encoding="utf-8"))
    assert rec["algorithm"] == "hac"


def test_sweep_cli_overrides_paths(tmp_path) -> None:
    from evaluation.threshold_calibration.scripts import sweep as sweep_mod

    messages, cache = _mini_dataset(tmp_path)
    dataset = tmp_path / "ds.json"
    dataset.write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "cli_sweep"
    code = sweep_mod.main(
        ["--dataset", str(dataset), "--cache", str(cache), "--out-dir", str(out_dir)]
    )
    assert code == 0
    assert (out_dir / "recommendation.json").exists()


def test_sweep_cli_selects_hac(tmp_path) -> None:
    from evaluation.threshold_calibration.scripts import sweep as sweep_mod

    messages, cache = _mini_dataset(tmp_path)
    dataset = tmp_path / "ds.json"
    dataset.write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "cli_sweep_hac"
    code = sweep_mod.main(
        [
            "--dataset",
            str(dataset),
            "--cache",
            str(cache),
            "--out-dir",
            str(out_dir),
            "--algorithm",
            "hac",
        ]
    )
    assert code == 0
    rec = json.loads((out_dir / "recommendation.json").read_text(encoding="utf-8"))
    assert rec["algorithm"] == "hac"
