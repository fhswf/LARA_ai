"""Run the classification baseline: build the dataset and call the frozen
production classifier once per unique item, cached in results/cache."""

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
from evaluation.classify_message.scripts.eval_common import (
    CACHE_PATH,
    DATA_DIR,
    DATENSATZ_A_PATH,
    RESULTS_DIR,
    JsonlCache,
    cache_key,
    prompt_fingerprint,
)
from evaluation.classify_message.scripts.prompt_variants import VARIANTS, get_variant


def load_datensatz(path: Path = DATENSATZ_A_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_type_items(records: list[dict]) -> tuple[list[dict], int]:
    """Unique legit texts -> type items with occurrence weight."""
    unique: dict[str, dict] = {}
    type_conflicts = 0
    for record in records:
        labels = record["labels"]
        text = record["text"].strip()
        entry = unique.get(text)
        if entry is None:
            unique[text] = {
                "true_type": labels["true_type"],
                "true_is_spam": labels.get("true_is_spam", False),
                "weight": 1,
            }
        else:
            entry["weight"] += 1
            if labels["true_type"] != entry["true_type"]:
                type_conflicts += 1
    items = []
    for index, (text, meta) in enumerate(unique.items(), start=1):
        items.append(
            {
                "id": f"T{index:04d}",
                "kind": "type",
                "text": text,
                "true_is_spam": meta["true_is_spam"],
                "true_type": meta["true_type"],
                "weight": meta["weight"],
                "subtype": None,
            }
        )
    return items, type_conflicts


def load_gold_items(data_dir: Path = DATA_DIR) -> list[dict]:
    items: list[dict] = []
    gold_spam = json.loads((data_dir / "gold_spam.json").read_text(encoding="utf-8"))
    for item in gold_spam["items"]:
        items.append({**item, "kind": "spam", "weight": 1})
    gold_mixed = json.loads((data_dir / "gold_mixed.json").read_text(encoding="utf-8"))
    for item in gold_mixed["items"]:
        items.append({**item, "kind": "mixed", "subtype": None, "weight": 1})
    gold_neg = json.loads((data_dir / "gold_negatives.json").read_text(encoding="utf-8"))
    for item in gold_neg["items"]:
        items.append(
            {
                "id": item["id"],
                "kind": "negative",
                "text": item["text"],
                "true_is_spam": False,
                "true_type": item["true_type"],
                "subtype": None,
                "weight": 1,
            }
        )
    return items


def load_type_corrections(
    path: Path = DATA_DIR / "type_label_corrections.json",
) -> list[dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["items"]


def apply_type_corrections(items: list[dict], corrections: list[dict]) -> None:
    """Apply reviewed gold-label corrections in place; fail loudly on drift."""
    by_text = {correction["text"]: correction for correction in corrections}
    seen: set[str] = set()
    for item in items:
        correction = by_text.get(item["text"])
        if correction is None:
            continue
        if item["true_type"] != correction["old_true_type"]:
            raise ValueError(
                f"Korrektur {correction['id']}: erwartet "
                f"{correction['old_true_type']!r}, gefunden {item['true_type']!r} "
                f"für {item['text']!r}"
            )
        item["true_type"] = correction["new_true_type"]
        seen.add(item["text"])
    missing = set(by_text) - seen
    if missing:
        raise ValueError(f"Korrektur-Texte nicht im Datensatz: {sorted(missing)}")


async def collect_predictions(
    items: list[dict],
    *,
    classify,
    cache: JsonlCache,
    model: str,
    fingerprint: str,
    concurrency: int = 4,
) -> list[dict]:
    semaphore = asyncio.Semaphore(concurrency)

    async def one(item: dict) -> dict:
        key = cache_key(item["text"], model, fingerprint)
        cached = cache.get(key)
        pred_is_spam, pred_type, error = None, None, None
        if cached is not None:
            pred_is_spam, pred_type = cached["is_spam"], cached["message_type"]
        else:
            async with semaphore:
                try:
                    result = await classify(item["text"])
                    pred_is_spam, pred_type = result["is_spam"], result["message_type"]
                    cache.put(key, {"is_spam": pred_is_spam, "message_type": pred_type})
                except Exception as exc:  # noqa: BLE001 — Fehler sichtbar machen, kein Retry
                    error = f"{type(exc).__name__}: {exc}"
        return {**item, "pred_is_spam": pred_is_spam, "pred_type": pred_type, "error": error}

    return list(await asyncio.gather(*(one(item) for item in items)))


def resolve_run_name(variant_name: str, run: str | None) -> str:
    return variant_name if run is None else run


def resolve_cache_model(model: str, reasoning_effort: str | None) -> str:
    return (
        model if reasoning_effort is None else f"{model}::reasoning={reasoning_effort}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None)
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="baseline")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high"),
        default=None,
    )
    parser.add_argument(
        "--type-only",
        action="store_true",
        help="Nur die Typ-Items klassifizieren (Golddateien noch nicht nötig).",
    )
    args = parser.parse_args(argv)

    variant = get_variant(args.variant)
    if variant.name != "baseline" and args.run == "baseline":
        parser.error("--run baseline ist für die eingefrorene Baseline reserviert")
    run_name = resolve_run_name(variant.name, args.run)

    records = load_datensatz()
    type_items, type_conflicts = load_type_items(records)
    items = type_items if args.type_only else type_items + load_gold_items()
    apply_type_corrections(items, load_type_corrections())
    if args.limit:
        items = items[: args.limit]

    fingerprint = prompt_fingerprint(variant.system_prompt, variant.few_shots)
    classify = partial(
        llm_client.classify_message,
        system_prompt=variant.system_prompt,
        few_shots=variant.few_shots,
        reasoning_effort=args.reasoning_effort,
    )
    cache = JsonlCache(CACHE_PATH)
    predictions = asyncio.run(
        collect_predictions(
            items,
            classify=classify,
            cache=cache,
            model=resolve_cache_model(settings.llm_model_name, args.reasoning_effort),
            fingerprint=fingerprint,
            concurrency=args.concurrency,
        )
    )
    out_path = (
        Path(args.out) if args.out else RESULTS_DIR / f"predictions_{run_name}.json"
    )
    payload = {
        "run": run_name,
        "prompt_variant": variant.name,
        "model": settings.llm_model_name,
        "reasoning_effort": args.reasoning_effort,
        "prompt_sha256": fingerprint,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_items": len(predictions),
        "n_errors": sum(1 for p in predictions if p["error"]),
        "type_conflicts": type_conflicts,
        "items": predictions,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(predictions)} Items klassifiziert ({payload['n_errors']} Fehler) -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
