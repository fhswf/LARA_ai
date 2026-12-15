"""Tests für die Embedding-Modellstudie (reine Funktionen, offline)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from evaluation.embedding_model_study.scripts import fetch_embeddings as fe
from evaluation.embedding_model_study.scripts import geometry_metrics as gm
from evaluation.embedding_model_study.scripts import model_comparison as mc
from evaluation.embedding_model_study.scripts import restore_embeddings as rse
from evaluation.embedding_model_study.scripts import study_common as sc


def test_candidates_and_paths():
    assert [c.model_id for c in sc.CANDIDATES] == [
        "openai/text-embedding-3-small",
        "openai/text-embedding-ada-002",
        "openai/text-embedding-3-large",
    ]
    small = sc.CANDIDATES[0]
    assert small.reference is True
    assert sc.cache_path(small) == sc.CALIBRATION_CACHE
    ada = sc.CANDIDATES[1]
    assert sc.cache_path(ada) == sc.EMBED_DIR / "text-embedding-ada-002.json"


def test_build_command_sets_model_env(tmp_path):
    candidate = sc.CANDIDATES[2]
    cache = tmp_path / "x.json"
    cmd, env = fe.build_command(candidate, cache)
    assert cmd[:5] == [
        "uv",
        "run",
        "python",
        "-m",
        "evaluation.threshold_calibration.scripts.embed_and_cache",
    ]
    assert cmd[cmd.index("--cache") + 1] == str(cache)
    assert cmd[cmd.index("--dataset") + 1] == str(sc.DATASET_PATH)
    assert env == {"EMBEDDING_MODEL": "openai/text-embedding-3-large"}


def _write_cache(path, model, ids, n_vec):
    path.write_text(
        json.dumps(
            {
                "model": model,
                "dim": 2,
                "ids": ids,
                "vectors": np.zeros((n_vec, 2)).tolist(),
            }
        ),
        encoding="utf-8",
    )


def test_cache_is_valid(tmp_path):
    candidate = sc.CANDIDATES[1]
    n = len(json.loads(sc.DATASET_PATH.read_text(encoding="utf-8")))
    path = tmp_path / "cache.json"
    ids = [f"A_{i:05d}" for i in range(n)]
    _write_cache(path, candidate.model_id, ids, n)
    ok, _ = fe.cache_is_valid(path, candidate)
    assert ok

    _write_cache(path, "other/model", ids, n)
    ok, detail = fe.cache_is_valid(path, candidate)
    assert not ok and "model" in detail.lower()


def _synthetic_session(sim, types, topics):
    return {
        "ids": [f"m{i}" for i in range(len(types))],
        "size": len(types),
        "band": "klein",
        "types": list(types),
        "topics": list(topics),
        "sim": np.asarray(sim, dtype=float),
        "nd_groups": {},
        "hn_groups": {},
    }


def test_knn_perfect_separation():
    sim = [
        [1.0, 0.9, 0.1, 0.1],
        [0.9, 1.0, 0.1, 0.1],
        [0.1, 0.1, 1.0, 0.8],
        [0.1, 0.1, 0.8, 1.0],
    ]
    data = _synthetic_session(sim, ["Frage"] * 4, [1, 1, 2, 2])
    assert gm.knn_topic_agreement({"s": data}, k=1) == pytest.approx(1.0)


def test_knn_mixed():
    sim = [[1.0, 0.9, 0.8], [0.9, 1.0, 0.1], [0.8, 0.1, 1.0]]
    data = _synthetic_session(sim, ["Frage"] * 3, [1, 2, 1])
    assert gm.knn_topic_agreement({"s": data}, k=1) == pytest.approx(1 / 3)


def test_separation_perfect():
    sim = [[1.0, 0.9, 0.1], [0.9, 1.0, 0.05], [0.1, 0.05, 1.0]]
    data = _synthetic_session(sim, ["Frage"] * 3, [1, 1, 2])
    row = gm.separation_stats({"s": data})["s"]
    assert row["auc"] == pytest.approx(1.0)
    assert row["delta_median"] > 0


def test_silhouette_none_for_single_topic():
    sim = [[1.0, 0.5], [0.5, 1.0]]
    data = _synthetic_session(sim, ["Frage"] * 2, [1, 1])
    assert gm.silhouette_by_topics({"s": data}) is None


def test_nd_hn_medians():
    sim = np.eye(3)
    sim[0, 1] = sim[1, 0] = 0.8
    sim[0, 2] = sim[2, 0] = 0.4
    data = _synthetic_session(sim, ["Frage"] * 3, [1, 1, 2])
    data["nd_groups"] = {"g": ["m0", "m1"]}
    data["hn_groups"] = {"h": ["m0", "m2"]}
    out = gm.nd_hn_medians({"s": data})
    assert out["nd_median"] == pytest.approx(0.8)
    assert out["hn_median"] == pytest.approx(0.4)


def test_oracle_peak_picks_max():
    aggs = [
        {"threshold": 0.25, "mean_ari": 0.2},
        {"threshold": 0.26, "mean_ari": 0.3},
        {"threshold": 0.28, "mean_ari": 0.52},
        {"threshold": 0.30, "mean_ari": 0.4},
        {"threshold": 0.32, "mean_ari": 0.1},
    ]
    peak = mc.oracle_peak(aggs)
    assert peak["threshold"] == 0.28 and peak["mean_ari"] == 0.52
    assert peak["interior"] is True


def test_oracle_peak_edge_not_interior():
    aggs = [
        {"threshold": 0.15, "mean_ari": 0.9},
        {"threshold": 0.155, "mean_ari": 0.1},
    ]
    assert mc.oracle_peak(aggs)["interior"] is False


def test_oracle_peak_near_edge_not_interior():
    aggs = [{"threshold": 0.15 + i * 0.005, "mean_ari": 0.1} for i in range(5)]
    aggs[-2] = {"threshold": aggs[-2]["threshold"], "mean_ari": 0.9}
    assert mc.oracle_peak(aggs)["interior"] is False


def test_extend_grid_clamps_at_zero():
    grid = [0.05 + i * 0.005 for i in range(5)]
    extended = mc.extend_grid(grid)
    assert min(extended) == 0.0
    assert extended[0] == 0.0
    assert extended == sorted(extended)
    high = [0.7 + i * 0.005 for i in range(5)]
    assert min(mc.extend_grid(high)) == 0.6


def test_rank_models_tie_breaker_hn():
    base = {"peak_ari": 0.50, "nd_recall": 0.65, "separation_auc": 0.9, "silhouette": 0.2}
    a = {"model": "A", "hn_merge": 0.55, **base}
    b = {"model": "B", "hn_merge": 0.40, **base}
    ranked = mc.rank_models([a, b])
    assert [r["model"] for r in ranked] == ["B", "A"]
    assert ranked[0]["tie"] is True and ranked[1]["tie"] is True


def test_rank_models_clear_winner_beats_tie_breaker():
    a = {
        "model": "A",
        "peak_ari": 0.60,
        "hn_merge": 0.9,
        "nd_recall": 0.1,
        "separation_auc": 0.5,
        "silhouette": 0.0,
    }
    b = {
        "model": "B",
        "peak_ari": 0.50,
        "hn_merge": 0.1,
        "nd_recall": 0.9,
        "separation_auc": 0.9,
        "silhouette": 0.5,
    }
    ranked = mc.rank_models([a, b])
    assert [r["model"] for r in ranked] == ["A", "B"]
    assert ranked[0]["tie"] is False and ranked[1]["tie"] is False


def test_aggregate_and_cv_synthetic():
    sim = [[1.0, 0.9, 0.1], [0.9, 1.0, 0.1], [0.1, 0.1, 1.0]]
    session = _synthetic_session(sim, ["Frage"] * 3, [1, 1, 2])
    session["size"] = 3
    session["band"] = "klein"
    data = {1: session}
    rows = mc.sweep_rows(data, [1], [0.1, 0.5, 0.95])
    aggs = mc.aggregate_by_threshold(rows)
    assert max(a["mean_ari"] for a in aggs) == pytest.approx(1.0)
    cv = mc.cv_best_ari(data, [[1]], [0.1, 0.5, 0.95])
    assert cv["mean"] == pytest.approx(1.0)
    assert cv["std"] == pytest.approx(0.0)


def _build_archive(tmp_path, slug="text-embedding-ada-002"):
    embed = tmp_path / "embeddings"
    embed.mkdir()
    cache = embed / f"{slug}.json"
    _write_cache(cache, "openai/text-embedding-ada-002", ["A_1", "A_2"], 2)
    archive = tmp_path / "archiv"
    manifest = rse.build_archives(embed_dir=embed, archive_dir=archive, slugs=[slug])
    return cache, archive, manifest


def test_build_and_restore_roundtrip(tmp_path):
    cache, archive, manifest = _build_archive(tmp_path)
    entry = manifest["text-embedding-ada-002"]
    assert entry["sha256"] == hashlib.sha256(cache.read_bytes()).hexdigest()
    assert (archive / "text-embedding-ada-002.json.xz").exists()

    target = tmp_path / "target" / "text-embedding-ada-002.json"
    assert rse.restore_cache("text-embedding-ada-002", target, archive, manifest) == "restored"
    assert target.read_bytes() == cache.read_bytes()
    assert rse.restore_cache("text-embedding-ada-002", target, archive, manifest) == "skipped"


def test_restore_keeps_mismatched_target(tmp_path):
    _, archive, manifest = _build_archive(tmp_path)
    target = tmp_path / "target.json"
    target.write_text("{}", encoding="utf-8")
    assert rse.restore_cache("text-embedding-ada-002", target, archive, manifest) == "mismatch"
    assert target.read_text(encoding="utf-8") == "{}"


def test_restore_corrupt_archive_raises(tmp_path):
    _, archive, manifest = _build_archive(tmp_path)
    (archive / "text-embedding-ada-002.json.xz").write_bytes(b"kaputt")
    target = tmp_path / "target.json"
    with pytest.raises(ValueError):
        rse.restore_cache("text-embedding-ada-002", target, archive, manifest)
    assert not target.exists()
