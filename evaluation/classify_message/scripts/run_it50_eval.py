"""Run the IT50 classification eval with latency and token measurement."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from backend.core.config import settings
from backend.services.llm_gateway import llm_client
from evaluation.classify_message.scripts import eval_common as ec
from evaluation.classify_message.scripts import it50_common as ic
from evaluation.classify_message.scripts.prompt_variants import VARIANTS, get_variant
from evaluation.classify_message.scripts.run_classify_eval import resolve_cache_model

IT50_RESULTS_DIR = ec.RESULTS_DIR / "it50"
IT50_CACHE_PATH = IT50_RESULTS_DIR / "cache" / "classify.jsonl"


async def collect_measured_predictions(
    items: list[dict],
    *,
    classify,
    cache: ec.JsonlCache,
    model: str,
    fingerprint: str,
    concurrency: int = 1,
    use_cache: bool = True,
    timeout_seconds: float | None = None,
) -> list[dict]:
    """Classify items, recording latency, token usage and cache provenance."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(item: dict) -> dict:
        key = ec.cache_key(item["text"], model, fingerprint)
        row = {
            **item,
            "pred_is_spam": None,
            "pred_type": None,
            "error": None,
            "latency_ms": None,
            "cache_hit": False,
            "usage": None,
            "timeout": False,
        }
        if use_cache:
            cached = cache.get(key)
            if cached is not None:
                row.update(
                    {
                        "pred_is_spam": cached["is_spam"],
                        "pred_type": cached["message_type"],
                        "cache_hit": True,
                    }
                )
                return row

        async with semaphore:
            start = time.perf_counter()
            try:
                call = classify(item["text"])
                if timeout_seconds is not None:
                    result = await asyncio.wait_for(call, timeout=timeout_seconds)
                else:
                    result = await call
                row["latency_ms"] = (time.perf_counter() - start) * 1000
                row["pred_is_spam"] = result["is_spam"]
                row["pred_type"] = result["message_type"]
                row["usage"] = result.get("usage")
                if use_cache:
                    cache.put(
                        key,
                        {
                            "is_spam": result["is_spam"],
                            "message_type": result["message_type"],
                        },
                    )
            except Exception as exc:  # noqa: BLE001 — failures stay visible
                row["latency_ms"] = (time.perf_counter() - start) * 1000
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["timeout"] = isinstance(exc, TimeoutError)
        return row

    return list(await asyncio.gather(*(one(item) for item in items)))


async def warm_up(classify, *, timeout_seconds: float | None = None) -> dict:
    """Prime the client/connection before measured calls."""
    try:
        call = classify("Warm-up: Wie spät ist es?")
        result = (
            await asyncio.wait_for(call, timeout=timeout_seconds)
            if timeout_seconds is not None
            else await call
        )
        return {
            "ok": True,
            "usage": result.get("usage"),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 — warm-up failures are reported
        return {"ok": False, "usage": None, "error": f"{type(exc).__name__}: {exc}"}


def resolve_run_name(variant_name: str, effort: str | None, run: str | None) -> str:
    if run is not None:
        return run
    return f"it50_{variant_name}_{effort or 'default'}"


def resolve_temperature(effort: str | None, explicit: float | None) -> float:
    """gpt-6-luna rejects temperature=0 while reasoning is active."""
    if explicit is not None:
        return explicit
    if effort in (None, "none"):
        return 0.0
    return 1.0


async def run_eval(
    items: list[dict],
    *,
    classify,
    cache: ec.JsonlCache,
    model: str,
    fingerprint: str,
    concurrency: int,
    use_cache: bool,
    timeout_seconds: float,
    do_warm_up: bool,
) -> tuple[dict | None, list[dict]]:
    """Run warm-up and measured calls in one event loop (shared async client)."""
    warm_up_result = None
    if do_warm_up:
        warm_up_result = await warm_up(classify, timeout_seconds=timeout_seconds)
    predictions = await collect_measured_predictions(
        items,
        classify=classify,
        cache=cache,
        model=model,
        fingerprint=fingerprint,
        concurrency=concurrency,
        use_cache=use_cache,
        timeout_seconds=timeout_seconds,
    )
    return warm_up_result, predictions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None)
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="v3_spamfix_luna_gpt")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high"),
        default=None,
    )
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Override; default is 0.0 for effort=none, 1.0 for active reasoning.",
    )
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args(argv)

    variant = get_variant(args.variant)
    run_name = resolve_run_name(variant.name, args.reasoning_effort, args.run)
    temperature = resolve_temperature(args.reasoning_effort, args.temperature)

    data = ic.load_it50()
    ic.validate_it50(data)
    items = ic.it50_items(data)
    if args.limit:
        items = items[: args.limit]

    fingerprint = ec.prompt_fingerprint(variant.system_prompt, variant.few_shots)
    classify = partial(
        llm_client.classify_message,
        system_prompt=variant.system_prompt,
        few_shots=variant.few_shots,
        reasoning_effort=args.reasoning_effort,
        include_usage=True,
        temperature=temperature,
    )
    cache = ec.JsonlCache(IT50_CACHE_PATH)

    warm_up_result, predictions = asyncio.run(
        run_eval(
            items,
            classify=classify,
            cache=cache,
            model=resolve_cache_model(
                settings.llm_model_name, args.reasoning_effort
            ),
            fingerprint=fingerprint,
            concurrency=args.concurrency,
            use_cache=not args.no_cache,
            timeout_seconds=args.timeout,
            do_warm_up=not args.no_warmup,
        )
    )

    out_path = (
        Path(args.out)
        if args.out
        else IT50_RESULTS_DIR / f"predictions_{run_name}.json"
    )
    payload = {
        "run": run_name,
        "dataset": "it50_real",
        "prompt_variant": variant.name,
        "model": settings.llm_model_name,
        "reasoning_effort": args.reasoning_effort,
        "temperature": temperature,
        "prompt_sha256": fingerprint,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_items": len(predictions),
        "n_errors": sum(1 for row in predictions if row["error"]),
        "n_timeouts": sum(1 for row in predictions if row["timeout"]),
        "cache_used": not args.no_cache,
        "concurrency": args.concurrency,
        "timeout_seconds": args.timeout,
        "warm_up": warm_up_result,
        "items": predictions,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{len(predictions)} Items klassifiziert "
        f"({payload['n_errors']} Fehler, {payload['n_timeouts']} Timeouts) "
        f"-> {out_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
