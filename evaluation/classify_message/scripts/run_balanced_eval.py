"""Run the balanced 600-item spam/negative eval with latency and usage."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from backend.core.config import settings
from backend.services.llm_gateway import llm_client
from evaluation.classify_message.scripts import balanced_common as bc
from evaluation.classify_message.scripts import eval_common as ec
from evaluation.classify_message.scripts.prompt_variants import VARIANTS, get_variant
from evaluation.classify_message.scripts.run_it50_eval import (
    resolve_cache_model,
    resolve_temperature,
    run_eval,
)

BALANCED_RESULTS_DIR = ec.RESULTS_DIR / "balanced600"
BALANCED_CACHE_PATH = BALANCED_RESULTS_DIR / "cache" / "classify.jsonl"


def resolve_run_name(effort: str | None, run: str | None) -> str:
    if run is not None:
        return run
    return f"balanced600_{effort or 'default'}"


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
        default="high",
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
    run_name = resolve_run_name(args.reasoning_effort, args.run)
    temperature = resolve_temperature(args.reasoning_effort, args.temperature)

    items = bc.load_balanced_items()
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
    cache = ec.JsonlCache(BALANCED_CACHE_PATH)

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
        else BALANCED_RESULTS_DIR / f"predictions_{run_name}.json"
    )
    payload = {
        "run": run_name,
        "dataset": "balanced600",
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
