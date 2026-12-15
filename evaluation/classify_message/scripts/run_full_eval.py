"""Run the full 1,864-item eval, reusing the balanced-600 predictions."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from backend.core.config import settings
from backend.services.llm_gateway import llm_client
from evaluation.classify_message.scripts import eval_common as ec
from evaluation.classify_message.scripts import full_common as fc
from evaluation.classify_message.scripts.prompt_variants import VARIANTS, get_variant
from evaluation.classify_message.scripts.run_it50_eval import (
    resolve_cache_model,
    resolve_temperature,
    run_eval,
)

FULL_CACHE_PATH = fc.FULL_RESULTS_DIR / "cache" / "classify.jsonl"
DEFAULT_BALANCED_PREDICTIONS = (
    ec.RESULTS_DIR / "balanced600" / "predictions_balanced600_none_temp1.json"
)


def resolve_run_name(effort: str | None, run: str | None) -> str:
    if run is not None:
        return run
    return f"full1864_{effort or 'default'}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None)
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="v3_spamfix_luna_gpt")
    parser.add_argument("--balanced-predictions", default=str(DEFAULT_BALANCED_PREDICTIONS))
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high"),
        default="none",
    )
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Default 1.0 for the temperature-control run; use 0.0 for none@t0.",
    )
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args(argv)

    variant = get_variant(args.variant)
    run_name = resolve_run_name(args.reasoning_effort, args.run)
    temperature = resolve_temperature(args.reasoning_effort, args.temperature)
    if not args.no_cache and temperature != 0.0:
        parser.error(
            "--no-cache is required for temperature != 0: the cache key does "
            "not include temperature"
        )

    fingerprint = ec.prompt_fingerprint(variant.system_prompt, variant.few_shots)
    balanced_path = Path(args.balanced_predictions)
    balanced = json.loads(balanced_path.read_text(encoding="utf-8"))
    if balanced.get("prompt_sha256") != fingerprint:
        parser.error(
            "Balanced-Predictions passen nicht zum Prompt-Fingerprint "
            f"({balanced.get('prompt_sha256')} != {fingerprint})"
        )
    if balanced.get("reasoning_effort") != args.reasoning_effort:
        parser.error("Balanced-Predictions haben einen anderen reasoning_effort")
    if balanced.get("temperature") != temperature:
        parser.error("Balanced-Predictions haben eine andere Temperatur")

    full_items, _ = fc.load_full_items()
    reuse_map = fc.build_reuse_map(balanced)
    if len(reuse_map["by_id"]) != 600 or len(reuse_map["by_negative_text"]) != 300:
        parser.error(
            "Balanced-Predictions decken nicht 300 Spam + 300 Negatives ab "
            f"({len(reuse_map['by_id'])} IDs, "
            f"{len(reuse_map['by_negative_text'])} negative Texte)"
        )

    new_items = fc.select_new_items(full_items, reuse_map)
    if args.limit:
        new_items = new_items[: args.limit]
    if not new_items:
        parser.error("Keine neuen Items zu klassifizieren")

    classify = partial(
        llm_client.classify_message,
        system_prompt=variant.system_prompt,
        few_shots=variant.few_shots,
        reasoning_effort=args.reasoning_effort,
        include_usage=True,
        temperature=temperature,
    )
    cache = ec.JsonlCache(FULL_CACHE_PATH)
    warm_up_result, new_predictions = asyncio.run(
        run_eval(
            new_items,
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

    if args.limit:
        output_items = new_predictions
        reuse_meta = None
    else:
        output_items = fc.merge_predictions(full_items, new_predictions, reuse_map)
        if len(output_items) != fc.EXPECTED_TOTAL:
            parser.error(
                f"Merge ergab {len(output_items)} statt {fc.EXPECTED_TOTAL} Items"
            )
        reuse_meta = {
            "source": str(balanced_path),
            "n_new_calls": len(new_predictions),
            "n_reused_items": len(output_items) - len(new_predictions),
            "n_reused_unique": len(reuse_map["by_id"]),
            "new_kinds": dict(Counter(item["kind"] for item in new_items)),
            "reused_kinds": dict(
                Counter(
                    item["kind"]
                    for item in output_items
                    if item.get("source") == "balanced600"
                )
            ),
        }

    out_path = (
        Path(args.out)
        if args.out
        else ec.RESULTS_DIR / f"predictions_{run_name}.json"
    )
    payload = {
        "run": run_name,
        "dataset": "full_1864_reused600",
        "prompt_variant": variant.name,
        "model": settings.llm_model_name,
        "reasoning_effort": args.reasoning_effort,
        "temperature": temperature,
        "prompt_sha256": fingerprint,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_items": len(output_items),
        "n_errors": sum(1 for row in output_items if row.get("error")),
        "n_timeouts": sum(1 for row in output_items if row.get("timeout")),
        "cache_used": not args.no_cache,
        "concurrency": args.concurrency,
        "timeout_seconds": args.timeout,
        "warm_up": warm_up_result,
        "reuse": reuse_meta,
        "items": output_items,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{len(new_predictions)} neue Calls, {len(output_items)} Items gesamt "
        f"({payload['n_errors']} Fehler, {payload['n_timeouts']} Timeouts) "
        f"-> {out_path}"
    )
    if reuse_meta:
        print(
            f"  reuse: {reuse_meta['n_reused_items']} Items aus "
            f"{reuse_meta['n_reused_unique']} unique Predictions"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
