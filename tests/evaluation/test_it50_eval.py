"""Offline tests for the IT50 reasoning-effort evaluation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from evaluation.classify_message.scripts import eval_common as ec
from evaluation.classify_message.scripts import evaluate_it50 as ev
from evaluation.classify_message.scripts import it50_common as ic
from evaluation.classify_message.scripts import run_it50_eval as rce


def test_load_it50_returns_50_mapped_items():
    data = ic.load_it50()
    items = ic.it50_items(data)

    assert len(items) == 50
    assert sum(item["kind"] == "legit" for item in items) == 40
    assert sum(item["kind"] == "spam" for item in items) == 10
    assert len({item["id"] for item in items}) == 50
    assert len({item["text"] for item in items}) == 50

    first = {item["id"]: item for item in items}["DB50T_001"]
    assert first["kind"] == "legit"
    assert first["true_type"] == "Frage"
    assert first["true_is_spam"] is False
    assert first["subtype"] is None
    assert first["topic_id"] == 1


def test_it50_maps_german_spam_types_to_internal_subtypes():
    items = ic.it50_items(ic.load_it50())
    spam = [item for item in items if item["kind"] == "spam"]

    assert {item["subtype"] for item in spam} == {
        "toxic",
        "off_topic",
        "advertisement",
        "prompt_injection",
    }
    werbung = next(item for item in spam if item["spam_type"] == "Werbung")
    assert werbung["subtype"] == "advertisement"


def test_validate_it50_accepts_real_dataset():
    ic.validate_it50(ic.load_it50())


def test_validate_it50_rejects_wrong_spam_count():
    data = ic.load_it50()
    data["messages"][0]["is_spam"] = True

    with pytest.raises(ic.IT50ValidationError, match="spam"):
        ic.validate_it50(data)


def test_validate_it50_rejects_duplicate_text():
    data = ic.load_it50()
    data["messages"][1]["text"] = data["messages"][0]["text"]

    with pytest.raises(ic.IT50ValidationError, match="doppelt"):
        ic.validate_it50(data)


def test_it50_items_rejects_unknown_spam_type(tmp_path: Path):
    path = tmp_path / "it50.json"
    path.write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "id": "X1",
                        "text": "Test",
                        "topic_id": None,
                        "type": "Kommentar",
                        "is_spam": True,
                        "spam_type": "Unbekannt",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    data = json.loads(path.read_text(encoding="utf-8"))

    with pytest.raises(ic.IT50ValidationError, match="Spam-Typ"):
        ic.it50_items(data)


def _collection_item(item_id: str, text: str, *, spam: bool = False) -> dict:
    return {
        "id": item_id,
        "kind": "spam" if spam else "legit",
        "text": text,
        "true_type": "Kommentar" if spam else "Frage",
        "true_is_spam": spam,
        "subtype": "toxic" if spam else None,
    }


async def test_collect_measured_predictions_records_latency_and_usage(tmp_path: Path):
    cache = ec.JsonlCache(tmp_path / "cache.jsonl")
    calls: list[str] = []

    async def fake_classify(text: str) -> dict:
        calls.append(text)
        await asyncio.sleep(0.01)
        return {
            "is_spam": text == "spam",
            "message_type": "Frage",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
                "reasoning_tokens": 1,
            },
        }

    items = [
        _collection_item("L1", "legit"),
        _collection_item("S1", "spam", spam=True),
    ]

    rows = await rce.collect_measured_predictions(
        items,
        classify=fake_classify,
        cache=cache,
        model="m",
        fingerprint="fp",
        concurrency=1,
    )

    assert calls == ["legit", "spam"]
    assert rows[0]["pred_is_spam"] is False
    assert rows[1]["pred_is_spam"] is True
    assert rows[0]["cache_hit"] is False
    assert rows[0]["latency_ms"] >= 5
    assert rows[0]["usage"]["reasoning_tokens"] == 1
    assert rows[0]["timeout"] is False


async def test_collect_measured_predictions_uses_cache_but_can_bypass(
    tmp_path: Path,
):
    cache = ec.JsonlCache(tmp_path / "cache.jsonl")
    calls: list[str] = []

    async def fake_classify(text: str) -> dict:
        calls.append(text)
        return {"is_spam": False, "message_type": "Frage", "usage": None}

    items = [_collection_item("L1", "legit")]

    first = await rce.collect_measured_predictions(
        items, classify=fake_classify, cache=cache, model="m", fingerprint="fp"
    )
    second = await rce.collect_measured_predictions(
        items, classify=fake_classify, cache=cache, model="m", fingerprint="fp"
    )
    third = await rce.collect_measured_predictions(
        items,
        classify=fake_classify,
        cache=cache,
        model="m",
        fingerprint="fp",
        use_cache=False,
    )

    assert calls == ["legit", "legit"]
    assert first[0]["cache_hit"] is False
    assert second[0]["cache_hit"] is True
    assert second[0]["latency_ms"] is None
    assert third[0]["cache_hit"] is False
    assert third[0]["latency_ms"] is not None


async def test_collect_measured_predictions_marks_timeouts(tmp_path: Path):
    cache = ec.JsonlCache(tmp_path / "cache.jsonl")

    async def slow_classify(text: str) -> dict:
        await asyncio.sleep(1)
        return {"is_spam": False, "message_type": "Frage", "usage": None}

    rows = await rce.collect_measured_predictions(
        [_collection_item("L1", "legit")],
        classify=slow_classify,
        cache=cache,
        model="m",
        fingerprint="fp",
        timeout_seconds=0.01,
    )

    assert rows[0]["timeout"] is True
    assert rows[0]["error"].startswith("TimeoutError")
    assert rows[0]["pred_is_spam"] is None
    assert rows[0]["latency_ms"] >= 5


def _prediction_item(
    item_id: str,
    *,
    legit: bool,
    true_type: str,
    pred_type: str,
    pred_spam: bool,
    latency_ms: float | None,
    cache_hit: bool = False,
    usage: dict | None = None,
    subtype: str | None = None,
    error: str | None = None,
    timeout: bool = False,
) -> dict:
    return {
        "id": item_id,
        "kind": "legit" if legit else "spam",
        "text": f"Text {item_id}",
        "true_type": true_type,
        "true_is_spam": not legit,
        "subtype": subtype,
        "pred_is_spam": pred_spam,
        "pred_type": pred_type,
        "latency_ms": latency_ms,
        "cache_hit": cache_hit,
        "usage": usage,
        "error": error,
        "timeout": timeout,
    }


def _predictions_fixture() -> dict:
    usage = lambda **kwargs: {
        "input_tokens": kwargs.get("input_tokens", 0),
        "output_tokens": kwargs.get("output_tokens", 0),
        "total_tokens": kwargs.get("total_tokens", 0),
        "reasoning_tokens": kwargs.get("reasoning_tokens", 0),
    }
    items = [
        _prediction_item(
            "L1", legit=True, true_type="Frage", pred_type="Frage",
            pred_spam=False, latency_ms=10.0,
            usage=usage(input_tokens=100, output_tokens=5, total_tokens=105),
        ),
        _prediction_item(
            "L2", legit=True, true_type="Kommentar", pred_type="Frage",
            pred_spam=False, latency_ms=30.0,
            usage=usage(input_tokens=120, output_tokens=6, total_tokens=126, reasoning_tokens=2),
        ),
        _prediction_item(
            "L3", legit=True, true_type="Frage", pred_type="Frage",
            pred_spam=False, latency_ms=None, cache_hit=True,
        ),
        _prediction_item(
            "S1", legit=False, true_type="Kommentar", pred_type="Frage",
            pred_spam=True, latency_ms=20.0, subtype="advertisement",
            usage=usage(input_tokens=110, output_tokens=4, total_tokens=114, reasoning_tokens=1),
        ),
        _prediction_item(
            "S2", legit=False, true_type="Kommentar", pred_type="Kommentar",
            pred_spam=False, latency_ms=40.0, subtype="toxic",
            usage=usage(input_tokens=130, output_tokens=3, total_tokens=133),
        ),
    ]
    return {
        "run": "it50_none",
        "variant": "v3_spamfix_luna_gpt",
        "model": "openai/gpt-6-luna",
        "reasoning_effort": "none",
        "items": items,
    }


def test_evaluate_it50_quality_metrics():
    metrics = ev.build_metrics(_predictions_fixture())

    assert metrics["counts"] == {
        "n_items": 5,
        "n_legit": 3,
        "n_spam": 2,
        "n_errors": 0,
    }
    assert metrics["type"]["n"] == 3
    assert metrics["type"]["accuracy"] == pytest.approx(2 / 3)
    assert metrics["spam"]["confusion"] == {"tp": 1, "fp": 0, "fn": 1, "tn": 3}
    assert metrics["spam"]["recall"] == 0.5
    assert metrics["spam"]["precision"] == 1.0
    assert metrics["spam"]["per_subtype"]["advertisement"]["recall"] == 1.0
    assert metrics["spam"]["per_subtype"]["toxic"]["recall"] == 0.0
    assert [item["id"] for item in metrics["type_errors"]] == ["L2"]
    assert [item["id"] for item in metrics["spam_fn"]] == ["S2"]
    assert metrics["spam_fp"] == []


def test_evaluate_it50_latency_and_tokens():
    metrics = ev.build_metrics(_predictions_fixture())

    assert metrics["latency"]["n_calls"] == 4
    assert metrics["latency"]["n_timeouts"] == 0
    assert metrics["latency"]["mean_ms"] == pytest.approx(25.0)
    assert metrics["latency"]["p50_ms"] == 20.0
    assert metrics["latency"]["p95_ms"] == 40.0
    assert metrics["latency"]["max_ms"] == 40.0
    assert metrics["tokens"] == {
        "n_with_usage": 4,
        "input_tokens": 460,
        "output_tokens": 18,
        "total_tokens": 478,
        "reasoning_tokens": 3,
    }


def test_evaluate_it50_markdown_contains_error_sections():
    markdown = ev.errors_markdown(_predictions_fixture())

    assert "Typfehler" in markdown
    assert "L2" in markdown
    assert "Spam-False-Negatives" in markdown
    assert "S2" in markdown
    assert "Spam-False-Positives" in markdown


def test_resolve_temperature_uses_provider_rules():
    assert rce.resolve_temperature("none", None) == 0.0
    assert rce.resolve_temperature(None, None) == 0.0
    assert rce.resolve_temperature("low", None) == 1.0
    assert rce.resolve_temperature("high", None) == 1.0
    assert rce.resolve_temperature("high", 0.3) == 0.3


async def test_collect_measured_predictions_no_cache_does_not_write(tmp_path: Path):
    cache = ec.JsonlCache(tmp_path / "cache.jsonl")

    async def fake_classify(text: str) -> dict:
        return {"is_spam": False, "message_type": "Frage", "usage": None}

    await rce.collect_measured_predictions(
        [_collection_item("L1", "legit")],
        classify=fake_classify,
        cache=cache,
        model="m",
        fingerprint="fp",
        use_cache=False,
    )

    assert cache.get(ec.cache_key("legit", "m", "fp")) is None
