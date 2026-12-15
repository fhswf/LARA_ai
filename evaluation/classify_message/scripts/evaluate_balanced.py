"""Compare balanced-600 predictions for reasoning effort none vs high."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from evaluation.classify_message.scripts import evaluate_it50 as ev

BALANCED_RESULTS_DIR = ev.IT50_RESULTS_DIR.parent / "balanced600"


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant pair counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, 2 * tail / (2**n))


def compare_predictions(none_payload: dict, high_payload: dict) -> dict:
    none_metrics = ev.build_metrics(none_payload)
    high_metrics = ev.build_metrics(high_payload)

    none_by_id = {item["id"]: item for item in none_payload["items"]}
    high_by_id = {item["id"]: item for item in high_payload["items"]}
    ids = sorted(set(none_by_id) & set(high_by_id))

    new_fp: list[str] = []
    resolved_fp: list[str] = []
    new_fn: list[str] = []
    resolved_fn: list[str] = []
    b = c = 0
    for item_id in ids:
        none_item = none_by_id[item_id]
        high_item = high_by_id[item_id]
        if none_item.get("error") or high_item.get("error"):
            continue
        true_spam = bool(none_item["true_is_spam"])
        none_spam = bool(none_item["pred_is_spam"])
        high_spam = bool(high_item["pred_is_spam"])
        if none_spam == true_spam and high_spam != true_spam:
            b += 1
        elif none_spam != true_spam and high_spam == true_spam:
            c += 1
        if not true_spam and not none_spam and high_spam:
            new_fp.append(item_id)
        if not true_spam and none_spam and not high_spam:
            resolved_fp.append(item_id)
        if true_spam and none_spam and not high_spam:
            new_fn.append(item_id)
        if true_spam and not none_spam and high_spam:
            resolved_fn.append(item_id)

    subtypes = sorted(
        set(none_metrics["spam"]["per_subtype"])
        | set(high_metrics["spam"]["per_subtype"])
    )
    per_subtype = {}
    for subtype in subtypes:
        none_recall = none_metrics["spam"]["per_subtype"].get(
            subtype, {"recall": 0.0}
        )["recall"]
        high_recall = high_metrics["spam"]["per_subtype"].get(
            subtype, {"recall": 0.0}
        )["recall"]
        per_subtype[subtype] = {
            "none": none_recall,
            "high": high_recall,
            "delta": high_recall - none_recall,
        }

    return {
        "n_pairs": len(ids),
        "none": none_metrics,
        "high": high_metrics,
        "delta": {
            "spam_recall": high_metrics["spam"]["recall"]
            - none_metrics["spam"]["recall"],
            "spam_precision": high_metrics["spam"]["precision"]
            - none_metrics["spam"]["precision"],
            "spam_f1": high_metrics["spam"]["f1"] - none_metrics["spam"]["f1"],
            "spam_mcc": high_metrics["spam"]["mcc"]
            - none_metrics["spam"]["mcc"],
            "type_accuracy": high_metrics["type"]["accuracy"]
            - none_metrics["type"]["accuracy"],
            "fp": high_metrics["spam"]["confusion"]["fp"]
            - none_metrics["spam"]["confusion"]["fp"],
            "fn": high_metrics["spam"]["confusion"]["fn"]
            - none_metrics["spam"]["confusion"]["fn"],
        },
        "new_fp": sorted(new_fp),
        "resolved_fp": sorted(resolved_fp),
        "new_fn": sorted(new_fn),
        "resolved_fn": sorted(resolved_fn),
        "per_subtype": per_subtype,
        "mcnemar": {"b": b, "c": c, "p": mcnemar_exact(b, c)},
    }


def errors_markdown(predictions: dict) -> str:
    metrics = ev.build_metrics(predictions)
    lines = [f"# Fehleranalyse Balanced-600 ({predictions.get('run')})", ""]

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
        "Typfehler (300 Negatives)",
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
        lambda item: (
            f"- [{item['id']}] {item.get('subtype') or 'legitimate'}: "
            f"{item['text']}"
        ),
    )
    return "\n".join(lines)


def comparison_markdown(
    comparison: dict, *, label_a: str = "none", label_b: str = "high"
) -> str:
    none = comparison["none"]
    high = comparison["high"]
    delta = comparison["delta"]
    lines = [
        f"# Balanced-600: {label_a} vs {label_b}",
        "",
        f"| Metrik | {label_a} | {label_b} | Delta |",
        "|---|---:|---:|---:|",
        f"| Typ-Accuracy (300 Negatives) | {none['type']['accuracy']:.4f} | {high['type']['accuracy']:.4f} | {delta['type_accuracy']:+.4f} |",
        f"| Spam-Precision | {none['spam']['precision']:.4f} | {high['spam']['precision']:.4f} | {delta['spam_precision']:+.4f} |",
        f"| Spam-Recall | {none['spam']['recall']:.4f} | {high['spam']['recall']:.4f} | {delta['spam_recall']:+.4f} |",
        f"| Spam-F1 | {none['spam']['f1']:.4f} | {high['spam']['f1']:.4f} | {delta['spam_f1']:+.4f} |",
        f"| Spam-MCC | {none['spam']['mcc']:.4f} | {high['spam']['mcc']:.4f} | {delta['spam_mcc']:+.4f} |",
        f"| FP | {none['spam']['confusion']['fp']} | {high['spam']['confusion']['fp']} | {delta['fp']:+d} |",
        f"| FN | {none['spam']['confusion']['fn']} | {high['spam']['confusion']['fn']} | {delta['fn']:+d} |",
        "",
        f"McNemar exakt: b={comparison['mcnemar']['b']}, c={comparison['mcnemar']['c']}, p={comparison['mcnemar']['p']:.4f}",
        "",
        f"- Neue FPs: {comparison['new_fp'] or 'keine'}",
        f"- Behobene FPs: {comparison['resolved_fp'] or 'keine'}",
        f"- Neue FNs: {comparison['new_fn'] or 'keine'}",
        f"- Behobene FNs: {comparison['resolved_fn'] or 'keine'}",
        "",
        "## Recall je Spam-Subtyp",
        "",
        f"| Subtyp | {label_a} | {label_b} | Delta |",
        "|---|---:|---:|---:|",
    ]
    for subtype, values in comparison["per_subtype"].items():
        lines.append(
            f"| {subtype} | {values['none']:.4f} | {values['high']:.4f} | "
            f"{values['delta']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Latenz und Tokens",
            "",
            "| Lauf | n | Mean | p50 | p95 | p99 | Max | Timeouts | Total-Tokens |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, display in (("none", label_a), ("high", label_b)):
        metrics = comparison[label]
        latency = metrics["latency"]
        tokens = metrics["tokens"]["total_tokens"]
        p50 = latency["p50_ms"]
        p95 = latency["p95_ms"]
        p99 = latency["p99_ms"]
        max_ms = latency["max_ms"]
        mean = latency["mean_ms"]
        fmt = lambda value: f"{value:.0f}" if value is not None else "n/a"
        lines.append(
            f"| {display} | {latency['n_calls']} | {fmt(mean)} | {fmt(p50)} | "
            f"{fmt(p95)} | {fmt(p99)} | {fmt(max_ms)} | "
            f"{latency['n_timeouts']} | {tokens} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_outputs(
    comparison: dict,
    high_predictions: dict,
    results_dir: Path,
    prefix: str,
    *,
    label_a: str = "none",
    label_b: str = "high",
) -> None:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    for label in ("none", "high"):
        (results_dir / f"metrics_{prefix}_{label}.json").write_text(
            json.dumps(comparison[label], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    (results_dir / f"comparison_{prefix}.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (results_dir / f"comparison_{prefix}.md").write_text(
        comparison_markdown(comparison, label_a=label_a, label_b=label_b),
        encoding="utf-8",
    )
    (results_dir / f"errors_{prefix}_high.md").write_text(
        errors_markdown(high_predictions), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="balanced600")
    parser.add_argument("--none-predictions", default=None)
    parser.add_argument("--high-predictions", default=None)
    parser.add_argument("--out-dir", default=str(BALANCED_RESULTS_DIR))
    parser.add_argument("--label-a", default="none")
    parser.add_argument("--label-b", default="high")
    args = parser.parse_args(argv)

    none_path = (
        Path(args.none_predictions)
        if args.none_predictions
        else Path(args.out_dir) / f"predictions_{args.prefix}_none.json"
    )
    high_path = (
        Path(args.high_predictions)
        if args.high_predictions
        else Path(args.out_dir) / f"predictions_{args.prefix}_high.json"
    )
    none_payload = json.loads(none_path.read_text(encoding="utf-8"))
    high_payload = json.loads(high_path.read_text(encoding="utf-8"))
    comparison = compare_predictions(none_payload, high_payload)
    write_outputs(
        comparison,
        high_payload,
        Path(args.out_dir),
        args.prefix,
        label_a=args.label_a,
        label_b=args.label_b,
    )
    delta = comparison["delta"]
    print(
        f"{args.label_a}: recall={comparison['none']['spam']['recall']:.3f} "
        f"fp={comparison['none']['spam']['confusion']['fp']} "
        f"fn={comparison['none']['spam']['confusion']['fn']} | "
        f"{args.label_b}: recall={comparison['high']['spam']['recall']:.3f} "
        f"fp={comparison['high']['spam']['confusion']['fp']} "
        f"fn={comparison['high']['spam']['confusion']['fn']} | "
        f"delta_recall={delta['spam_recall']:+.3f} "
        f"new_fp={len(comparison['new_fp'])} "
        f"resolved_fn={len(comparison['resolved_fn'])} "
        f"mcnemar_p={comparison['mcnemar']['p']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
