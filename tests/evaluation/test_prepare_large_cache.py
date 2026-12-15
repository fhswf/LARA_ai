"""TDD tests for prepare_large_cache (offline, synthetic + tmp files)."""

from __future__ import annotations

import hashlib
import json

import pytest

from evaluation.threshold_calibration.scripts import prepare_large_cache as plc


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_copy_verified_roundtrip_and_idempotent(tmp_path):
    source = tmp_path / "src.json"
    source.write_bytes(b'{"model": "x"}')
    expected = _sha(source.read_bytes())
    target = tmp_path / "sub" / "dst.json"
    assert plc.copy_verified(source, target, expected) == "copied"
    assert target.read_bytes() == source.read_bytes()
    assert plc.copy_verified(source, target, expected) == "skipped"


def test_copy_verified_rejects_wrong_sha(tmp_path):
    source = tmp_path / "src.json"
    source.write_bytes(b"data")
    target = tmp_path / "dst.json"
    with pytest.raises(ValueError):
        plc.copy_verified(source, target, "0" * 64)
    assert not target.exists()


def test_validate_cache_checks_dim_and_ids(tmp_path, synthetic_dataset):
    messages, cache = synthetic_dataset
    dataset = tmp_path / "ds.json"
    dataset.write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")
    info = plc.validate_cache(dataset, cache, expected_dim=3, expected_model="synthetic")
    assert info["n"] == len(messages)
    assert info["dim"] == 3
    assert info["model"] == "synthetic"


def test_validate_cache_rejects_wrong_model(tmp_path, synthetic_dataset):
    messages, cache = synthetic_dataset
    dataset = tmp_path / "ds.json"
    dataset.write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        plc.validate_cache(dataset, cache, expected_dim=3, expected_model="other")
