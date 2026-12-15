"""Aggregate baseline predictions into metrics + a readable error file."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from backend.services.llm_gateway import is_trivial_spam
from evaluation.classify_message.scripts.eval_common import (
    RESULTS_DIR,
    spam_metrics,
    type_metrics,
    weighted_accuracy,
    wilson_ci,
)


def build_metrics(predictions: dict) -> dict:
    items = [item for item in predictions["items"] if item["error"] is None]
    type_items = [item for item in items if item["kind"] == "type"]
    spam_items = [item for item in items if item["kind"] == "spam"]
    mixed_items = [item for item in items if item["kind"] == "mixed"]
    negative_items = [item for item in items if item["kind"] == "negative"]

    unique_pairs = [(item["true_type"], item["pred_type"]) for item in type_items]
    weights = [item["weight"] for item in type_items]
    mixed_pass = sum(
        1
        for item in mixed_items
        if item["pred_is_spam"] == item["true_is_spam"]
        and (item["true_is_spam"] or item["pred_type"] == item["true_type"])
    )
    spam_rows = [
        (item["true_is_spam"], item["pred_is_spam"], item["subtype"]) for item in spam_items
    ]
    balanced_rows = [
        (item["true_is_spam"], item["pred_is_spam"], item["subtype"])
        for item in spam_items + negative_items
    ]
    fps = [item for item in type_items if item["pred_is_spam"]]
    prefilter_hits = [item for item in type_items if is_trivial_spam(item["text"])]
    balanced_slice = spam_metrics(balanced_rows)
    balanced_confusion = balanced_slice["confusion"]
    return {
        "meta": {
            "run": predictions.get("run"),
            "model": predictions.get("model"),
            "prompt_sha256": predictions.get("prompt_sha256"),
            "created": predictions.get("created"),
            "n_items": predictions.get("n_items"),
            "n_errors": predictions.get("n_errors"),
            "type_conflicts": predictions.get("type_conflicts"),
        },
        "type_unique": type_metrics(unique_pairs),
        "type_weighted": weighted_accuracy(unique_pairs, weights),
        "mixed": {
            "n": len(mixed_items),
            "n_pass": mixed_pass,
            "pass_rate": mixed_pass / len(mixed_items) if mixed_items else 0.0,
        },
        "spam": spam_metrics(spam_rows),
        "negatives": {
            "n_type_items": len(type_items),
            "fp_type_items": len(fps),
            "fp_rate": len(fps) / len(type_items) if type_items else 0.0,
            "fp_ids": [item["id"] for item in fps],
        },
        "balanced": {
            "n_pos": len(spam_items),
            "n_neg": len(negative_items),
            **balanced_slice,
            "accuracy_ci": wilson_ci(
                balanced_confusion["tp"] + balanced_confusion["tn"], balanced_slice["n"]
            ),
        },
        "prefilter": {
            "n_type_items": len(prefilter_hits),
            "n_correct_spam": sum(1 for item in prefilter_hits if item["pred_is_spam"]),
        },
        "errors": {
            "type_unique": sum(1 for item in type_items if item["pred_type"] != item["true_type"]),
            "spam_fn": sum(1 for item in spam_items if not item["pred_is_spam"]),
            "spam_fp": sum(
                1 for item in spam_items if item["pred_is_spam"] and not item["true_is_spam"]
            ),
            "mixed_fail": len(mixed_items) - mixed_pass,
        },
    }


def errors_markdown(predictions: dict) -> str:
    items = [item for item in predictions["items"] if item["error"] is None]
    type_errors = [
        item for item in items if item["kind"] == "type" and item["pred_type"] != item["true_type"]
    ]
    spam_fn = [item for item in items if item["kind"] == "spam" and not item["pred_is_spam"]]
    spam_fp = [
        item
        for item in items
        if item["kind"] == "spam" and item["pred_is_spam"] and not item["true_is_spam"]
    ]
    mixed_fail = [
        item
        for item in items
        if item["kind"] == "mixed"
        and (
            item["pred_is_spam"] != item["true_is_spam"]
            or (not item["true_is_spam"] and item["pred_type"] != item["true_type"])
        )
    ]
    errored = [item for item in predictions["items"] if item["error"]]
    lines = [f"# Fehleranalyse ({predictions.get('run')})", ""]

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
        "Typfehler (Unique-Sicht)",
        type_errors,
        lambda item: (
            f"- [{item['id']}] (Gewicht {item['weight']}) "
            f"{item['true_type']} -> {item['pred_type']}: {item['text']}"
        ),
    )
    section(
        "Spam-False-Negatives",
        spam_fn,
        lambda item: f"- [{item['id']}] {item['subtype']}: {item['text']}",
    )
    section(
        "Spam-False-Positives",
        spam_fp,
        lambda item: f"- [{item['id']}] {item['subtype']}: {item['text']}",
    )
    def mixed_line(item: dict) -> str:
        if item["true_is_spam"]:
            expected = "erwartet (spam=True, Typ beliebig)"
        else:
            expected = f"erwartet (spam={item['true_is_spam']}, {item['true_type']})"
        return (
            f"- [{item['id']}] {expected}, erhalten "
            f"(spam={item['pred_is_spam']}, {item['pred_type']}): {item['text']}"
        )

    section(
        "Mischfälle (Fail)",
        mixed_fail,
        mixed_line,
    )
    section(
        "Fehlerhafte LLM-Calls",
        errored,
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
    for section in ("type_unique", "type_weighted", "mixed", "spam", "negatives", "balanced"):
        for key, value in metrics[section].items():
            if isinstance(value, (int, float)) or value is None:
                rows.append({"section": section, "metric": key, "value": value})
    with (results_dir / f"metrics_{run}.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["section", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)
    (results_dir / f"errors_{run}.md").write_text(markdown, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default=None)
    parser.add_argument("--run", default="baseline")
    args = parser.parse_args(argv)
    path = (
        Path(args.predictions)
        if args.predictions
        else RESULTS_DIR / f"predictions_{args.run}.json"
    )
    predictions = json.loads(path.read_text(encoding="utf-8"))
    metrics = build_metrics(predictions)
    write_outputs(metrics, errors_markdown(predictions), RESULTS_DIR, args.run)
    print(
        f"run={args.run} type_acc={metrics['type_unique']['accuracy']:.3f} "
        f"spam_recall={metrics['spam']['recall']:.3f} "
        f"fp_rate={metrics['negatives']['fp_rate']:.4f} "
        f"balanced_acc={metrics['balanced']['accuracy']:.3f} "
        f"-> {RESULTS_DIR}/metrics_{args.run}.json"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
