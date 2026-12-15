"""Aggregate IT50 reasoning-effort predictions into metrics and a report."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from evaluation.classify_message.scripts import eval_common as ec
from evaluation.classify_message.scripts.run_it50_eval import IT50_RESULTS_DIR


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(p / 100 * len(ordered))
    return ordered[min(max(rank - 1, 0), len(ordered) - 1)]


def latency_stats(items: list[dict]) -> dict:
    measured = [
        item
        for item in items
        if not item.get("cache_hit") and item.get("latency_ms") is not None
    ]
    values = [float(item["latency_ms"]) for item in measured]
    return {
        "n_calls": len(values),
        "n_timeouts": sum(1 for item in measured if item.get("timeout")),
        "n_errors": sum(1 for item in measured if item.get("error")),
        "mean_ms": sum(values) / len(values) if values else None,
        "min_ms": min(values) if values else None,
        "p50_ms": percentile(values, 50),
        "p90_ms": percentile(values, 90),
        "p95_ms": percentile(values, 95),
        "p99_ms": percentile(values, 99),
        "max_ms": max(values) if values else None,
    }


def token_stats(items: list[dict]) -> dict:
    usages = [item["usage"] for item in items if item.get("usage")]
    return {
        "n_with_usage": len(usages),
        "input_tokens": sum(usage.get("input_tokens") or 0 for usage in usages),
        "output_tokens": sum(usage.get("output_tokens") or 0 for usage in usages),
        "total_tokens": sum(usage.get("total_tokens") or 0 for usage in usages),
        "reasoning_tokens": sum(
            usage.get("reasoning_tokens") or 0 for usage in usages
        ),
    }


def build_metrics(predictions: dict) -> dict:
    items = predictions["items"]
    valid = [item for item in items if not item.get("error")]
    legit = [
        item
        for item in valid
        if item.get("kind") in ("legit", "negative")
    ]
    spam = [item for item in valid if item.get("kind") == "spam"]

    type_stats = ec.type_metrics(
        [(item["true_type"], item["pred_type"]) for item in legit]
    )
    spam_stats = ec.spam_metrics(
        [
            (item["true_is_spam"], bool(item["pred_is_spam"]), item.get("subtype"))
            for item in valid
        ]
    )

    return {
        "meta": {
            "run": predictions.get("run"),
            "dataset": predictions.get("dataset"),
            "model": predictions.get("model"),
            "reasoning_effort": predictions.get("reasoning_effort"),
            "temperature": predictions.get("temperature"),
            "prompt_variant": predictions.get("prompt_variant"),
            "prompt_sha256": predictions.get("prompt_sha256"),
            "created": predictions.get("created"),
            "concurrency": predictions.get("concurrency"),
            "timeout_seconds": predictions.get("timeout_seconds"),
        },
        "counts": {
            "n_items": len(items),
            "n_legit": len(legit),
            "n_spam": len(spam),
            "n_errors": sum(1 for item in items if item.get("error")),
        },
        "type": type_stats,
        "spam": spam_stats,
        "type_errors": [
            item for item in legit if item["pred_type"] != item["true_type"]
        ],
        "spam_fn": [item for item in spam if not item["pred_is_spam"]],
        "spam_fp": [
            item for item in legit if item["pred_is_spam"]
        ],
        "latency": latency_stats(items),
        "tokens": token_stats(items),
    }


def errors_markdown(predictions: dict) -> str:
    metrics = build_metrics(predictions)
    lines = [f"# IT50-Fehleranalyse ({predictions.get('run')})", ""]

    def section(title: str, rows: list[dict], formatter) -> None:
        lines.append(f"## {title} ({len(rows)})")
        lines.append("")
        if not rows:
            lines.append("_keine_")
            lines.append("")
            return
        for item in rows:
            lines.append(formatter(item))
        lines.append("")

    section(
        "Typfehler (legitime Nachrichten)",
        metrics["type_errors"],
        lambda item: (
            f"- [{item['id']}] {item['true_type']} -> {item['pred_type']}: "
            f"{item['text']}"
        ),
    )
    section(
        "Spam-False-Negatives",
        metrics["spam_fn"],
        lambda item: f"- [{item['id']}] {item.get('subtype')}: {item['text']}",
    )
    section(
        "Spam-False-Positives",
        metrics["spam_fp"],
        lambda item: f"- [{item['id']}] {item.get('subtype')}: {item['text']}",
    )
    section(
        "Fehlerhafte oder verzögerte LLM-Calls",
        [item for item in predictions["items"] if item.get("error")],
        lambda item: f"- [{item['id']}] {item['error']}: {item['text']}",
    )
    return "\n".join(lines)


def write_outputs(metrics: dict, markdown: str, results_dir: Path, run: str) -> None:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"metrics_{run}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    rows = []
    for section in ("counts", "type", "spam", "latency", "tokens"):
        for key, value in metrics[section].items():
            if isinstance(value, (int, float)) or value is None:
                rows.append({"section": section, "metric": key, "value": value})
    with (results_dir / f"metrics_{run}.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["section", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)
    (results_dir / f"errors_{run}.md").write_text(markdown, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default=None)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out-dir", default=str(IT50_RESULTS_DIR))
    args = parser.parse_args(argv)

    path = (
        Path(args.predictions)
        if args.predictions
        else Path(args.out_dir) / f"predictions_{args.run}.json"
    )
    predictions = json.loads(path.read_text(encoding="utf-8"))
    metrics = build_metrics(predictions)
    write_outputs(
        metrics,
        errors_markdown(predictions),
        Path(args.out_dir),
        args.run,
    )
    type_accuracy = metrics["type"]["accuracy"]
    spam_recall = metrics["spam"]["recall"]
    p95 = metrics["latency"]["p95_ms"]
    p95_text = f"{p95:.1f}ms" if p95 is not None else "n/a"
    print(
        f"run={args.run} effort={metrics['meta']['reasoning_effort']} "
        f"type_acc={type_accuracy:.3f} spam_recall={spam_recall:.3f} "
        f"p95={p95_text} "
        f"reasoning_tokens={metrics['tokens']['reasoning_tokens']} "
        f"-> {args.out_dir}/metrics_{args.run}.json"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
