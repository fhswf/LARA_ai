"""Offline tests for the Luna common helpers and summary generation."""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from pathlib import Path
from types import SimpleNamespace

from evaluation.summarize_cluster.luna_summary_eval.scripts import eval_common as ec
from evaluation.summarize_cluster.luna_summary_eval.scripts import (
    generate_summaries as gs,
)

DATA_HASH = "2b9be43cb080652a943a5c5311b8963381e4fc99f1ba2d92b4f5b4992d596521"

PROMPT_V1 = (
    "Du fasst gruppierte studentische Rückmeldungen einer Vorlesung zusammen. "
    "Erstelle EINE prägnante deutsche Zusammenfassung (maximal 1-2 Sätze), die das "
    "gemeinsame Thema der Gruppe widerspiegelt. Nenne keine Namen und erfinde nichts."
)

PROMPT_V2 = (
    "Du bist ein präziser Assistent für Dozenten und "
    "fasst gruppierte studentische Rückmeldungen einer Vorlesung zusammen. "
    "Nenne alle eigenständigen wesentlichen Anliegen, gruppiert unter einem kurzen "
    "Oberbegriff, in maximal 30 Wörtern – so knapp wie möglich; Stichpunkte sind "
    "erlaubt. Fasse inhaltlich gleiche Anliegen zusammen. Die 30-Wörter-Grenze ist "
    "hart und schließt den Oberbegriff ein. Bleibe eng an den Nachrichten: keine "
    "Namen, keine Umkehrungen, keine Übertragung von Eigenschaften, keine Ergänzungen."
)


def test_new_package_paths_are_self_contained():
    assert ec.EVAL_ROOT.name == "luna_summary_eval"
    assert ec.DATA_DIR == ec.EVAL_ROOT / "data"
    assert ec.RESULTS_DIR == ec.EVAL_ROOT / "results"
    assert ec.CACHE_DIR == ec.RESULTS_DIR / "cache"
    assert (ec.REPO_ROOT / "pyproject.toml").is_file()


def test_data_contains_fifty_clusters_without_pilot_marker_and_expected_hash():
    path = ec.DATA_DIR / "eval_clusters.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["clusters"]) == 50
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DATA_HASH


def test_v1_and_v2_prompts_and_luna_defaults():
    assert ec.PROMPT_V1 == PROMPT_V1
    assert ec.PROMPT_V2 == PROMPT_V2
    assert ec.VARIANT_PROMPTS == {
        "v1": PROMPT_V1,
        "v2": PROMPT_V2,
    }
    assert ec.SUMMARIZER_MODEL == "openai/gpt-6-luna"
    assert ec.SUMMARIZER_REASONING_EFFORT == "none"


def test_variant_display_names_and_report_slugs_cover_every_variant():
    assert ec.VARIANT_DISPLAY_NAMES == {
        "v1": "V1",
        "v2": "V2",
    }
    assert ec.VARIANT_REPORT_SLUGS == {
        "v1": "V1",
        "v2": "V2",
    }
    assert set(ec.VARIANT_DISPLAY_NAMES) == set(ec.VARIANT_PROMPTS)
    assert set(ec.VARIANT_REPORT_SLUGS) == set(ec.VARIANT_PROMPTS)


def test_v2_prompt_allows_lists_and_caps_words_without_sentence_requirement():
    assert "maximal 30 Wörtern" in ec.PROMPT_V2
    assert "so knapp wie möglich" in ec.PROMPT_V2
    assert "Stichpunkte sind erlaubt" in ec.PROMPT_V2
    assert "kurzen Oberbegriff" in ec.PROMPT_V2
    assert "alle eigenständigen wesentlichen Anliegen" in ec.PROMPT_V2
    assert "30-Wörter-Grenze ist hart" in ec.PROMPT_V2
    assert "schließt den Oberbegriff ein" in ec.PROMPT_V2
    assert "in einem Satz" not in ec.PROMPT_V2
    assert "höchstens 3" not in ec.PROMPT_V2


def test_length_metrics_exposes_25_and_30_word_thresholds():
    text_26 = " ".join(f"w{i}" for i in range(26))
    metrics_26 = ec.length_metrics(text_26)
    assert metrics_26["words"] == 26
    assert metrics_26["short_ok"] is False
    assert metrics_26["short_ok_25"] is False
    assert metrics_26["short_ok_30"] is True

    text_31 = " ".join(f"w{i}" for i in range(31))
    metrics_31 = ec.length_metrics(text_31)
    assert metrics_31["short_ok_25"] is False
    assert metrics_31["short_ok_30"] is False


def test_filter_clusters_selects_known_ids_and_rejects_unknown():
    data = json.loads(
        (ec.DATA_DIR / "eval_clusters.json").read_text(encoding="utf-8")
    )
    selected = ec.filter_clusters(
        data["clusters"], ["S70_T14", "S14_T11", "S70_T14"]
    )
    assert [c["cluster_id"] for c in selected] == ["S14_T11", "S70_T14"]
    with __import__("pytest").raises(ValueError, match="unknown cluster"):
        ec.filter_clusters(data["clusters"], ["S99_T99"])


def test_select_clusters_accepts_an_explicit_id_subset():
    data = json.loads(
        (ec.DATA_DIR / "eval_clusters.json").read_text(encoding="utf-8")
    )
    selected = gs.select_clusters(
        data["clusters"], cluster_ids=["S70_T14", "S14_T11"]
    )
    assert [c["cluster_id"] for c in selected] == ["S14_T11", "S70_T14"]


def test_judge_constants_match_the_blind_three_judge_design():
    assert ec.API_JUDGE_MODELS == ("openai/gpt-4o",)
    assert ec.MANUAL_JUDGE_MODELS == (
        "google/gemini-3.8-flash",
        "deepseek/deepseek-v4.1-flash",
    )
    assert ec.JUDGE_MODELS == (
        "openai/gpt-4o",
        "google/gemini-3.8-flash",
        "deepseek/deepseek-v4.1-flash",
    )
    assert ec.DIMENSIONS == (
        "thema_treue",
        "abdeckung",
        "praegnanz",
        "erfindungsfreiheit",
        "sprache",
    )
    assert ec.manual_judge_slug("google/gemini-3.8-flash") == "gemini"
    assert ec.manual_judge_slug("deepseek/deepseek-v4.1-flash") == "deepseek"


def test_select_clusters_returns_all_fifty_sorted():
    data = json.loads(
        (ec.DATA_DIR / "eval_clusters.json").read_text(encoding="utf-8")
    )
    selected = gs.select_clusters(data["clusters"])
    assert len(selected) == 50
    assert [c["cluster_id"] for c in selected] == sorted(
        c["cluster_id"] for c in data["clusters"]
    )


def test_summary_cache_payload_includes_reasoning_and_variant():
    payload = gs.summary_cache_payload("v2", "Prompt", ["a"], "none")
    assert payload["variant"] == "v2"
    assert payload["reasoning_effort"] == "none"
    assert payload["intent"] == "summarize"
    other = gs.summary_cache_payload("v2", "Prompt", ["a"], "high")
    assert ec.cache_key(ec.SUMMARIZER_MODEL, payload) != ec.cache_key(
        ec.SUMMARIZER_MODEL, other
    )


async def test_summarize_one_sends_luna_and_reasoning_none():
    captured = {}

    class FakeResponses:
        async def parse(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                output_parsed=SimpleNamespace(summary="Kurzer Satz."),
                usage=SimpleNamespace(input_tokens=12, output_tokens=3),
                model=kwargs["model"],
            )

    client = SimpleNamespace(responses=FakeResponses())
    result = await gs.summarize_one(
        client,
        "Prompt",
        ["a", "b"],
        model=ec.SUMMARIZER_MODEL,
        reasoning_effort=ec.SUMMARIZER_REASONING_EFFORT,
    )
    assert captured["model"] == "openai/gpt-6-luna"
    assert captured["reasoning"] == {"effort": "none"}
    assert captured["temperature"] == 0
    assert result == ("Kurzer Satz.", 12, 3, "openai/gpt-6-luna")


def test_existing_entries_are_loaded_by_cluster_and_variant(tmp_path: Path):
    path = tmp_path / "summaries.json"
    path.write_text(
        json.dumps(
            [
                {"cluster_id": "S01_T01", "variant": "v1", "summary": "A"},
                {"cluster_id": "S01_T02", "variant": "v2", "summary": "B"},
            ]
        ),
        encoding="utf-8",
    )
    loaded = gs._load_existing(path)
    assert loaded[("S01_T01", "v1")]["summary"] == "A"
    assert loaded[("S01_T02", "v2")]["summary"] == "B"


def test_spearman_constant_input_returns_nan_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ec.spearman([5, 5, 5], [4, 5, 3])
    assert math.isnan(result)
