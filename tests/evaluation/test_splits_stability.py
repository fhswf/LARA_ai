"""TDD tests for splits + stability (Task 10, offline synthetic data)."""

from __future__ import annotations

from evaluation.threshold_calibration.scripts.calib_common import THRESHOLD_GRID
from evaluation.threshold_calibration.scripts.splits import (
    band_stratified_folds,
    run_splits,
    stratified_split,
)
from evaluation.threshold_calibration.scripts.stability import (
    bootstrap_ci,
    run_stability,
)
from evaluation.threshold_calibration.scripts.sweep import band_of


def test_stratified_split_covers_all_sizes() -> None:
    sizes: dict[int, int] = {}
    sid = 1
    for size, count in {6: 3, 8: 3, 20: 6, 42: 4}.items():
        for _ in range(count):
            sizes[sid] = size
            sid += 1
    train, test = stratified_split(sizes, seed=42)
    for size in (6, 8, 20, 42):
        group = {s for s, sz in sizes.items() if sz == size}
        assert group & set(train)
        assert group & set(test)
    assert set(train) | set(test) == set(sizes)
    assert not set(train) & set(test)


def test_stratified_split_deterministic() -> None:
    sizes = {i: 20 for i in range(1, 7)}
    assert stratified_split(sizes, seed=42) == stratified_split(sizes, seed=42)


def test_band_folds_stratify_over_bands() -> None:
    sizes: dict[int, int] = {}
    sid = 1
    for size, count in {6: 10, 30: 10, 52: 10}.items():
        for _ in range(count):
            sizes[sid] = size
            sid += 1
    folds = band_stratified_folds(sizes, n_folds=5, seed=42)
    assert len(folds) == 5
    assert sorted(s for fold in folds for s in fold) == sorted(sizes)
    for fold in folds:
        assert {band_of(sizes[s]) for s in fold} == {"klein", "mittel", "gross"}


def test_bootstrap_ci_width_and_determinism() -> None:
    values = [0.2, 0.5, 0.8, 0.4, 0.6, 0.9]
    first = bootstrap_ci(values, n=200, seed=42)
    second = bootstrap_ci(values, n=200, seed=42)
    assert first == second
    assert first[1] > first[0]


def test_run_splits_writes_outputs(synthetic_dataset, tmp_path) -> None:
    messages, cache = synthetic_dataset
    out_dir = tmp_path / "splits"
    result = run_splits(messages, cache, out_dir, tau_star=0.4)
    for name in ("splits.json", "splits_train_curve.csv", "folds.csv"):
        assert (out_dir / name).exists(), name
    assert result["tau_star_train"] in THRESHOLD_GRID
    assert result["test_at_train_tau"]["n_sessions"] >= 1
    for fold in result["folds"]:
        assert fold["tau_star_fold"] in THRESHOLD_GRID


def test_run_splits_deterministic(synthetic_dataset, tmp_path) -> None:
    messages, cache = synthetic_dataset
    first = run_splits(messages, cache, tmp_path / "a", tau_star=0.4)
    second = run_splits(messages, cache, tmp_path / "b", tau_star=0.4)
    assert first == second


def test_run_stability_outputs_and_determinism(synthetic_dataset, tmp_path) -> None:
    messages, cache = synthetic_dataset
    out_dir = tmp_path / "stability"
    run_stability(
        messages, cache, out_dir, tau_star=0.4, n_bootstrap=50, n_permutations=3
    )
    for name in (
        "stability.json",
        "ci_by_threshold.csv",
        "paired_bootstrap.csv",
        "order_permutation.json",
        "stability_ci.png",
        "order_permutation.png",
    ):
        assert (out_dir / name).exists(), name
    first = (out_dir / "order_permutation.json").read_text(encoding="utf-8")
    run_stability(
        messages, cache, out_dir, tau_star=0.4, n_bootstrap=50, n_permutations=3
    )
    second = (out_dir / "order_permutation.json").read_text(encoding="utf-8")
    assert first == second


def test_splits_cli_overrides_paths(tmp_path, synthetic_dataset) -> None:
    import json

    from evaluation.threshold_calibration.scripts import splits as sp

    messages, cache = synthetic_dataset
    dataset = tmp_path / "ds.json"
    dataset.write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "cli_splits"
    code = sp.main(
        ["--dataset", str(dataset), "--cache", str(cache), "--out-dir", str(out_dir)]
    )
    assert code == 0
    assert (out_dir / "splits.json").exists()


def test_run_splits_hac_algorithm(synthetic_dataset, tmp_path) -> None:
    messages, cache = synthetic_dataset
    result = run_splits(
        messages,
        cache,
        tmp_path / "splits_hac",
        tau_star=0.4,
        grid=[0.3, 0.4, 0.5],
        algorithm="hac",
    )
    assert result["algorithm"] == "hac"


def test_run_stability_hac_algorithm(synthetic_dataset, tmp_path) -> None:
    messages, cache = synthetic_dataset
    result = run_stability(
        messages,
        cache,
        tmp_path / "stability_hac",
        tau_star=0.4,
        n_bootstrap=10,
        n_permutations=1,
        grid=[0.3, 0.4, 0.5],
        algorithm="hac",
    )
    assert result["algorithm"] == "hac"


def test_stability_cli_uses_recommendation(tmp_path, synthetic_dataset) -> None:
    import json

    from evaluation.threshold_calibration.scripts import stability as st

    messages, cache = synthetic_dataset
    dataset = tmp_path / "ds.json"
    dataset.write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")
    rec = tmp_path / "recommendation.json"
    rec.write_text(json.dumps({"tau_star": 0.5}), encoding="utf-8")
    out_dir = tmp_path / "cli_stability"
    code = st.main(
        [
            "--dataset", str(dataset),
            "--cache", str(cache),
            "--out-dir", str(out_dir),
            "--recommendation", str(rec),
        ]
    )
    assert code == 0
    assert (out_dir / "stability.json").exists()
