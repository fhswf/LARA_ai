"""TDD tests for the small-vs-large calibration comparison (offline, synthetic)."""

from __future__ import annotations

import pytest

from evaluation.threshold_calibration.scripts import compare_models as cm


def test_final_tau_prefers_maximin_alternative():
    rec = {
        "tau_star": 0.28,
        "alternatives": [
            {"metric": "uniform_mean_f1_plateau_mid", "tau": 0.2375},
            {"metric": "maximin_band_ari", "tau": 0.31},
        ],
    }
    assert cm.final_tau(rec) == 0.31


def test_final_tau_falls_back_to_tau_star():
    assert cm.final_tau({"tau_star": 0.5, "alternatives": []}) == 0.5


def test_paired_delta_direction_and_ci():
    a = [0.5] * 20
    b = [0.9] * 20
    res = cm.paired_delta(a, b, n=200, seed=42)
    assert res["mean_delta"] == pytest.approx(0.4)
    assert res["p_better"] >= 0.95
    assert res["ci_lo"] <= res["mean_delta"] <= res["ci_hi"]


def test_paired_delta_zero_for_identical():
    values = [0.4, 0.6, 0.5, 0.7]
    res = cm.paired_delta(values, values, n=200, seed=42)
    assert res["mean_delta"] == pytest.approx(0.0)
    assert 0.0 <= res["p_better"] <= 0.1
