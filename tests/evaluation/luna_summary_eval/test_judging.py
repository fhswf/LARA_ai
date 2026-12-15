"""Offline tests for the judge pipeline and manual judging handoff."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.summarize_cluster.luna_summary_eval.scripts import eval_common as ec
from evaluation.summarize_cluster.luna_summary_eval.scripts import (
    export_manual_judging as em,
)
from evaluation.summarize_cluster.luna_summary_eval.scripts import (
    import_manual_judgments as im,
)
from evaluation.summarize_cluster.luna_summary_eval.scripts import run_judges as rj


def _valid_judgment(**overrides):
    data = {
        "cluster_id": "S01_T01",
        "thema_treue": 5,
        "abdeckung": 4,
        "praegnanz": 5,
        "erfindungsfreiheit": 4,
        "sprache": 5,
        "halluzination": False,
        "begruendung": "Passt zum Thema.",
    }
    data.update(overrides)
    return data


def _judgment_entry(cid: str, judge: str, score: int = 5) -> dict:
    return {
        "cluster_id": cid,
        "judge": judge,
        "rubric_version": 2,
        "scores": {dim: score for dim in ec.DIMENSIONS},
        "halluzination": False,
        "begruendung": "Passt zum Thema.",
        "input_tokens": 10,
        "output_tokens": 2,
        "cached": False,
    }


def _summary_entry(
    cid: str, summary: str = "Kurzer Satz.", variant: str = "v1"
) -> dict:
    return {
        "cluster_id": cid,
        "variant": variant,
        "summary": summary,
        "input_tokens": 10,
        "output_tokens": 2,
        "response_model": ec.SUMMARIZER_MODEL,
        "reasoning_effort": ec.SUMMARIZER_REASONING_EFFORT,
        "cached": False,
    }


def _cluster(cid: str, size: int = 2) -> dict:
    return {
        "cluster_id": cid,
        "size": size,
        "topic_label": "Testthema",
        "messages": [
            {"message_id": f"{cid}_m{k}", "text": f"nachricht {k}"}
            for k in range(size)
        ],
    }


def test_validate_judgment_accepts_complete_entry():
    result = rj.validate_judgment(_valid_judgment())
    assert result["thema_treue"] == 5
    assert result["halluzination"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("thema_treue", 0),
        ("abdeckung", 6),
        ("praegnanz", True),
        ("sprache", "5"),
    ],
)
def test_validate_judgment_rejects_invalid_scores(field, value):
    with pytest.raises((ValueError, TypeError)):
        rj.validate_judgment(_valid_judgment(**{field: value}))


def test_validate_judgment_rejects_missing_key():
    data = _valid_judgment()
    del data["begruendung"]
    with pytest.raises(ValueError, match="misses keys"):
        rj.validate_judgment(data)


def test_build_judge_payload_is_blind_to_prompt_and_variant():
    payload = rj.build_judge_payload(
        "Vorlesungstempo", ["zu schnell", "nicht mitgekommen"], "Das Tempo war zu hoch."
    )
    joined = payload["system"] + "\n" + payload["user"]
    assert "GOLD-THEMA: Vorlesungstempo" in joined
    assert "zu schnell" in joined
    assert ec.PROMPT_V1 not in joined
    assert ec.PROMPT_V2 not in joined
    assert "variant" not in joined.lower()


def test_answers_paths_live_in_variant_folders():
    assert em.answers_path_for(
        "google/gemini-3.8-flash", variant="v1"
    ) == (ec.RESULTS_DIR / "manual_judging_v1" / "gemini_answers.md")
    assert em.answers_path_for(
        "deepseek/deepseek-v4.1-flash", variant="v2"
    ) == (
        ec.RESULTS_DIR
        / "manual_judging_v2"
        / "deepseek_answers.md"
    )


def test_make_batches_produces_five_batches_of_ten():
    entries = [
        _summary_entry(f"S{number:02d}_T01", f"Summary {number}.")
        for number in range(50, 0, -1)
    ]
    batches = em.make_batches(entries, batch_size=10, variant="v1")
    assert len(batches) == 5
    assert [len(batch) for batch in batches] == [10, 10, 10, 10, 10]
    assert batches[0][0]["cluster_id"] == "S01_T01"
    assert batches[-1][-1]["cluster_id"] == "S50_T01"


def test_build_batch_prompt_contains_all_cases_and_format():
    clusters = {cid: _cluster(cid) for cid in ("S01_T01", "S02_T01")}
    entries = [
        _summary_entry("S01_T01", "Erster Satz."),
        _summary_entry("S02_T01", "Zweiter Satz."),
    ]
    prompt = em.build_batch_prompt(entries, clusters)
    assert "Es folgen 2 unabhängige Fälle" in prompt
    assert "cluster_id: S01_T01" in prompt
    assert "cluster_id: S02_T01" in prompt
    assert '"Erster Satz."' in prompt
    assert "GOLD-THEMA: Testthema" in prompt
    assert "JSON-Array" in prompt
    assert ec.PROMPT_V1 not in prompt
    assert ec.PROMPT_V2 not in prompt
    assert "variant" not in prompt.lower()


def test_answers_template_has_one_section_per_batch():
    template = em.build_answers_template(5, judge="google/gemini-3.8-flash")
    assert template.count("## Batch") == 5
    assert "Gemini" in template
    assert "NEUEN Gemini-Chat" in template


def test_parse_answers_reads_one_json_array():
    raw = "Hier ist das JSON:\n" + json.dumps([_valid_judgment()]) + "\nEnde."
    parsed = im.parse_answers(raw)
    assert parsed["S01_T01"]["thema_treue"] == 5


def test_parse_answers_rejects_duplicate_cluster_ids():
    raw = json.dumps([_valid_judgment(), _valid_judgment()])
    with pytest.raises(ValueError, match="doppelte cluster_id"):
        im.parse_answers(raw)


def test_parse_answers_file_reads_batch_sections():
    text = (
        "# Antworten\n\n"
        "## Batch 1\n\n"
        + json.dumps([_valid_judgment(cluster_id="S01_T01")])
        + "\n\n## Batch 2\n\n"
        + json.dumps([_valid_judgment(cluster_id="S02_T01")])
        + "\n\n## Batch 3\n\n"
    )
    parsed = im.parse_answers_file(text)
    assert set(parsed) == {"S01_T01", "S02_T01"}


def test_merge_judgments_preserves_api_judge_and_adds_manual_source():
    existing = [_judgment_entry("S01_T01", "openai/gpt-4o")]
    imported = {
        "S01_T01": {
            **{dim: 4 for dim in ec.DIMENSIONS},
            "halluzination": False,
            "begruendung": "Manuell geprüft.",
        }
    }
    merged = im.merge_judgments(
        existing, imported, "google/gemini-3.8-flash"
    )
    assert len(merged) == 2
    manual = next(e for e in merged if e["judge"] == "google/gemini-3.8-flash")
    assert manual["source"] == "manual-web-ui"
    assert manual["rubric_version"] == 2
    assert manual["scores"]["thema_treue"] == 4
    assert any(e["judge"] == "openai/gpt-4o" for e in merged)


def test_merge_judgments_is_idempotent():
    imported = {
        "S01_T01": {
            **{dim: 4 for dim in ec.DIMENSIONS},
            "halluzination": False,
            "begruendung": "Manuell geprüft.",
        }
    }
    once = im.merge_judgments([], imported, "deepseek/deepseek-v4.1-flash")
    twice = im.merge_judgments(once, imported, "deepseek/deepseek-v4.1-flash")
    assert once == twice


def test_judgments_paths_use_variant_names():
    assert rj.judgments_path("v1") == (
        ec.RESULTS_DIR / "judgments_v1.json"
    )
    assert rj.judgments_path("v2") == (
        ec.RESULTS_DIR / "judgments_v2.json"
    )


def test_judgments_path_uses_a_custom_results_dir(tmp_path: Path):
    assert rj.judgments_path("v2", results_dir=tmp_path) == (
        tmp_path / "judgments_v2.json"
    )


def test_selected_summaries_are_only_requested_variant_and_sorted():
    summaries = [
        _summary_entry("S02_T01"),
        _summary_entry("S01_T01"),
        _summary_entry("S03_T01", variant="v2"),
    ]
    selected = rj.select_summaries(summaries, "v1")
    assert [entry["cluster_id"] for entry in selected] == ["S01_T01", "S02_T01"]
    selected_v2 = rj.select_summaries(summaries, "v2")
    assert [entry["cluster_id"] for entry in selected_v2] == ["S03_T01"]


def test_manual_answers_file_created_with_empty_batches(tmp_path: Path):
    path = tmp_path / "gemini_answers.md"
    path.write_text(em.build_answers_template(5), encoding="utf-8")
    assert path.read_text(encoding="utf-8").count("## Batch") == 5


def test_make_batches_filters_explicit_cluster_ids():
    entries = [
        _summary_entry("S01_T01"),
        _summary_entry("S02_T01"),
        _summary_entry("S03_T01"),
    ]
    batches = em.make_batches(
        entries, batch_size=10, variant="v1", cluster_ids=["S03_T01", "S01_T01"]
    )
    assert len(batches) == 1
    assert [entry["cluster_id"] for entry in batches[0]] == ["S01_T01", "S03_T01"]


def test_select_summaries_filters_explicit_cluster_ids():
    summaries = [
        _summary_entry("S02_T01"),
        _summary_entry("S01_T01"),
        _summary_entry("S03_T01"),
    ]
    selected = rj.select_summaries(
        summaries, "v1", cluster_ids=["S03_T01", "S01_T01"]
    )
    assert [entry["cluster_id"] for entry in selected] == ["S01_T01", "S03_T01"]


def test_rubric_2_is_current_and_accepts_lists():
    assert rj.RUBRIC_VERSION == 2
    system = rj.JUDGE_SYSTEM
    assert "alle wesentlichen, unterschiedlichen Anliegen" in system
    assert "Satz oder Stichpunkte sind erlaubt" in system
    assert "maximal 30 Wörtern" in system
    assert "genau ein kurzer Satz" not in system


def test_build_judge_payload_always_uses_rubric_2():
    payload = rj.build_judge_payload(
        "Testthema", ["nachricht"], "Zusammenfassung."
    )
    assert payload["system"] == rj.JUDGE_SYSTEM
    assert "Satz oder Stichpunkte sind erlaubt" in payload["system"]
    assert "genau ein kurzer Satz" not in payload["system"]


def test_build_batch_prompt_uses_rubric_2():
    clusters = {"S01_T01": _cluster("S01_T01")}
    entries = [_summary_entry("S01_T01", "Erster Satz.")]
    prompt = em.build_batch_prompt(entries, clusters)
    assert "Satz oder Stichpunkte sind erlaubt" in prompt
    assert "genau ein kurzer Satz" not in prompt
