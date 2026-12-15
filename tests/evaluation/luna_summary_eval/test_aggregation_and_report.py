"""Offline tests for rubric-2 metrics, validation, and report generation."""

from __future__ import annotations

import json

import pytest

from evaluation.summarize_cluster.luna_summary_eval.scripts import aggregate as ag
from evaluation.summarize_cluster.luna_summary_eval.scripts import eval_common as ec
from evaluation.summarize_cluster.luna_summary_eval.scripts import report_luna as rv


def _cluster(cid: str, size: int, label: str) -> dict:
    return {
        "cluster_id": cid,
        "size": size,
        "topic_label": label,
        "messages": [
            {"message_id": f"{cid}_m{k}", "text": f"nachricht {k}"}
            for k in range(size)
        ],
    }


def _summary(cid: str, text: str, variant: str = "v1") -> dict:
    return {
        "cluster_id": cid,
        "variant": variant,
        "summary": text,
        "input_tokens": 10,
        "output_tokens": 2,
        "response_model": ec.SUMMARIZER_MODEL,
        "reasoning_effort": ec.SUMMARIZER_REASONING_EFFORT,
        "cached": False,
    }


def _judgment(cid: str, judge: str, score: int = 5, hallucination: bool = False) -> dict:
    return {
        "cluster_id": cid,
        "judge": judge,
        "rubric_version": 2,
        "scores": {dim: score for dim in ec.DIMENSIONS},
        "halluzination": hallucination,
        "begruendung": "Passt zum Thema.",
        "input_tokens": 10,
        "output_tokens": 2,
        "cached": False,
    }


def _fixture():
    clusters = [
        _cluster("S01_T01", 2, "Thema A"),
        _cluster("S02_T01", 4, "Thema B"),
        _cluster("S03_T01", 8, "Thema C"),
    ]
    summaries = [
        _summary("S01_T01", "Kurzer Satz zu A."),
        _summary("S02_T01", "Kurzer Satz zu B."),
        _summary("S03_T01", "Kurzer Satz zu C."),
    ]
    judgments = [
        _judgment(cid, judge)
        for cid in ("S01_T01", "S02_T01", "S03_T01")
        for judge in ec.JUDGE_MODELS
    ]
    return clusters, summaries, judgments


def test_per_cluster_metrics_contains_lengths_and_judge_means():
    cluster = _cluster("S01_T01", 2, "Thema A")
    summary = _summary("S01_T01", "Ein kurzer Satz.")
    judgments = [_judgment("S01_T01", judge, score=4) for judge in ec.JUDGE_MODELS]
    row = ag.per_cluster_metrics(cluster, summary, judgments)
    assert row["band"] == "2-3"
    assert row["len_words"] == 3
    assert row["len_one_sentence"] is True
    assert row["judge_mean_abdeckung"] == 4
    assert row["halluzination_any"] is False
    assert row["halluzination_all"] is False


def test_validate_summaries_accepts_complete_luna_v1_run():
    clusters, summaries, _ = _fixture()
    validated = ag.validate_summaries(clusters, summaries)
    assert len(validated) == 3


def test_validate_summaries_rejects_wrong_model():
    clusters, summaries, _ = _fixture()
    summaries[0]["response_model"] = "anderes/modell"
    with pytest.raises(ValueError, match="response_model"):
        ag.validate_summaries(clusters, summaries)


def test_validate_summaries_rejects_missing_cluster():
    clusters, summaries, _ = _fixture()
    with pytest.raises(ValueError, match="Summaries"):
        ag.validate_summaries(clusters, summaries[:-1])


def test_validate_judgments_accepts_three_judges_per_cluster():
    clusters, _, judgments = _fixture()
    ag.validate_judgments(clusters, judgments)


def test_validate_judgments_rejects_missing_judge():
    clusters, _, judgments = _fixture()
    with pytest.raises(ValueError, match="deepseek"):
        ag.validate_judgments(clusters, judgments[:-1])


def test_validate_judgments_rejects_rubric_1():
    clusters, _, judgments = _fixture()
    judgments[0]["rubric_version"] = 1
    with pytest.raises(ValueError, match="rubric_version"):
        ag.validate_judgments(clusters, judgments)


def test_build_metrics_contains_overall_bands_and_agreement():
    clusters, summaries, judgments = _fixture()
    metrics = ag.build_metrics(clusters, summaries, judgments)
    assert metrics["n_clusters"] == 3
    assert metrics["rubric_version"] == 2
    assert metrics["judges"] == list(ec.JUDGE_MODELS)
    assert metrics["overall"]["n"] == 3
    assert metrics["overall"]["one_sentence_rate"] == 1.0
    assert set(metrics["bands"]) == {"2-3", "4-5", "8"}
    assert metrics["agreement"]["abdeckung"]["exact"] == 1.0
    assert metrics["agreement"]["halluzination"]["n"] == 3


def test_report_paths_use_only_v1_and_v2():
    assert rv.report_path_for("v1").name == "V1_REPORT_LUNA.md"
    assert rv.report_path_for("v2").name == "V2_REPORT_LUNA.md"


def test_build_report_contains_luna_v1_setup_results_and_limitations():
    clusters, summaries, judgments = _fixture()
    metrics = ag.build_metrics(clusters, summaries, judgments)
    report = rv.build_report(
        clusters,
        summaries,
        judgments,
        metrics,
        created="2026-10-23",
        data_hash="abc123",
    )
    assert "# V1-Volltest mit gpt-6-luna" in report
    assert "openai/gpt-6-luna" in report
    assert "Reasoning: `none`" in report
    assert "**Rubrik:** 2" in report
    assert ec.PROMPT_V1 in report
    assert "abc123" in report
    assert "3 Cluster" in report
    assert "openai/gpt-4o" in report
    assert "google/gemini-3.8-flash" in report
    assert "deepseek/deepseek-v4.1-flash" in report
    assert "9 Urteile" in report
    assert "Kurzer Satz zu A." in report
    assert "Keine Gold-Summaries" in report
    assert "manuell" in report


def test_build_report_contains_only_the_requested_variant():
    clusters, summaries, judgments = _fixture()
    metrics = ag.build_metrics(clusters, summaries, judgments)
    report = rv.build_report(
        clusters,
        summaries,
        judgments,
        metrics,
        created="2026-10-23",
        data_hash="abc123",
    )
    assert "# V1-Volltest" in report
    assert "# V2-Volltest" not in report


def test_metrics_are_strict_json_serializable():
    clusters, summaries, judgments = _fixture()
    metrics = ag.build_metrics(clusters, summaries, judgments)
    json.dumps(metrics, allow_nan=False)


def test_report_uses_repo_relative_artifact_paths():
    clusters, summaries, judgments = _fixture()
    metrics = ag.build_metrics(clusters, summaries, judgments)
    report = rv.build_report(
        clusters,
        summaries,
        judgments,
        metrics,
        created="2026-10-23",
        data_hash="abc123",
    )
    assert str(ec.EVAL_ROOT) not in report
    assert (
        "evaluation/summarize_cluster/luna_summary_eval/results/summaries.json" in report
    )


def test_build_report_lists_hallucination_flags():
    clusters, summaries, judgments = _fixture()
    judgments[0]["halluzination"] = True
    judgments[0]["begruendung"] = "Erfundene Aussage."
    metrics = ag.build_metrics(clusters, summaries, judgments)
    report = rv.build_report(
        clusters,
        summaries,
        judgments,
        metrics,
        created="2026-10-23",
        data_hash="abc123",
    )
    assert "### Halluzinationsflags" in report
    assert "S01_T01" in report
    assert "Erfundene Aussage." in report


def test_validate_summaries_filters_by_variant():
    clusters, summaries, _ = _fixture()
    v2 = [{**entry, "variant": "v2"} for entry in summaries]
    validated = ag.validate_summaries(clusters, v2, variant="v2")
    assert len(validated) == 3
    with pytest.raises(ValueError, match="Summaries"):
        ag.validate_summaries(clusters, v2, variant="v1")


def test_build_metrics_exposes_25_and_30_word_rates_for_v2():
    clusters, _, judgments = _fixture()
    text_26 = " ".join(f"w{i}" for i in range(26))
    summaries = [
        _summary("S01_T01", text_26, variant="v2"),
        _summary("S02_T01", "Kurzer Satz zu B.", variant="v2"),
        _summary("S03_T01", "Kurzer Satz zu C.", variant="v2"),
    ]
    metrics = ag.build_metrics(clusters, summaries, judgments, variant="v2")
    assert metrics["overall"]["short_ok_25_rate"] == pytest.approx(2 / 3)
    assert metrics["overall"]["short_ok_30_rate"] == 1.0
    assert metrics["clusters"][0]["len_short_ok_25"] is False
    assert metrics["clusters"][0]["len_short_ok_30"] is True


def test_build_report_for_v2_uses_prompt_title_and_length_rows():
    clusters, summaries, judgments = _fixture()
    v2 = [{**entry, "variant": "v2"} for entry in summaries]
    metrics = ag.build_metrics(clusters, v2, judgments, variant="v2")
    report = rv.build_report(
        clusters,
        v2,
        judgments,
        metrics,
        created="2026-10-23",
        data_hash="abc123",
        variant="v2",
        prompt=ec.PROMPT_V2,
        display_name="V2",
        title="# V2-Volltest mit gpt-6-luna",
    )
    assert "# V2-Volltest mit gpt-6-luna" in report
    assert ec.PROMPT_V2 in report
    assert "**Rubrik:** 2" in report
    assert "Wörter ≤ 25" in report
    assert "Wörter ≤ 30" in report
    assert "judgments_v2.json" in report
    assert "metrics_v2.json" in report
    assert "manual_judging_v2" in report


def test_write_metrics_uses_variant_specific_filenames(tmp_path):
    clusters, summaries, judgments = _fixture()
    v2 = [{**entry, "variant": "v2"} for entry in summaries]
    metrics = ag.build_metrics(clusters, v2, judgments, variant="v2")
    ag.write_metrics(metrics, results_dir=tmp_path, variant="v2")
    assert (tmp_path / "metrics_v2.json").is_file()
    assert (tmp_path / "metrics_v2.csv").is_file()
