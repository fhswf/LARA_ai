"""Compare two classification runs with paired tests and error clusters."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from evaluation.classify_message.scripts.aggregate_classify import build_metrics
from evaluation.classify_message.scripts.eval_common import RESULTS_DIR


def mcnemar_exact(b: int, c: int) -> dict:
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n": 0, "p": 1.0}
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return {"b": b, "c": c, "n": n, "p": min(1.0, p)}


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda index: p_values[index])
    adjusted = [1.0] * m
    previous = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, p_values[index] * (m - rank))
        previous = max(previous, value)
        adjusted[index] = previous
    return adjusted


def _items(payload: dict) -> dict[str, dict]:
    return {
        item["id"]: item
        for item in payload["items"]
        if item.get("error") is None
    }


def _paired_correctness(
    base: dict,
    variant: dict,
    *,
    include,
    correct,
) -> dict:
    base_items = _items(base)
    variant_items = _items(variant)
    b = 0
    c = 0
    for item_id, base_item in base_items.items():
        if not include(base_item) or item_id not in variant_items:
            continue
        base_ok = correct(base_item)
        variant_ok = correct(variant_items[item_id])
        if not base_ok and variant_ok:
            b += 1
        elif base_ok and not variant_ok:
            c += 1
    return {"b": b, "c": c}


def paired_type_correctness(base: dict, variant: dict) -> dict:
    return _paired_correctness(
        base,
        variant,
        include=lambda item: item["kind"] == "type",
        correct=lambda item: item["true_type"] == item["pred_type"],
    )


def paired_spam_correctness(base: dict, variant: dict) -> dict:
    return _paired_correctness(
        base,
        variant,
        include=lambda item: item["kind"] in {"spam", "negative"},
        correct=lambda item: item["true_is_spam"] == item["pred_is_spam"],
    )


def paired_mixed_b_correctness(base: dict, variant: dict) -> dict:
    return _paired_correctness(
        base,
        variant,
        include=lambda item: item["kind"] == "mixed" and item["true_is_spam"],
        correct=lambda item: item["pred_is_spam"],
    )


def _type_entry(item: dict, base_item: dict, variant_item: dict) -> dict:
    return {
        "id": item["id"],
        "text": item["text"],
        "true_type": item["true_type"],
        "base_pred": base_item["pred_type"],
        "variant_pred": variant_item["pred_type"],
    }


def _fp_entry(item: dict, base_item: dict, variant_item: dict) -> dict:
    return {
        "id": item["id"],
        "text": item["text"],
        "true_type": item["true_type"],
        "base_pred_type": base_item["pred_type"],
        "variant_pred_type": variant_item["pred_type"],
    }


def _spam_entry(item: dict, base_item: dict, variant_item: dict) -> dict:
    return {
        "id": item["id"],
        "text": item["text"],
        "subtype": item["subtype"],
        "base_pred_type": base_item["pred_type"],
        "variant_pred_type": variant_item["pred_type"],
    }


def _mixed_pass(item: dict) -> bool:
    if item["true_is_spam"]:
        return bool(item["pred_is_spam"])
    return not item["pred_is_spam"] and item["pred_type"] == item["true_type"]


def _mixed_entry_pair(item: dict, base_item: dict, variant_item: dict) -> dict:
    return {
        "id": item["id"],
        "text": item["text"],
        "base_pass": _mixed_pass(base_item),
        "variant_pass": _mixed_pass(variant_item),
    }


def cluster_deltas(base: dict, variant: dict) -> dict:
    base_items = _items(base)
    variant_items = _items(variant)
    result = {
        "type": {"fixed": [], "new": [], "unchanged": []},
        "fp": {"fixed": [], "new": [], "unchanged": []},
        "spam_fn": {"fixed": [], "new": [], "unchanged": []},
        "mixed": {
            group: {
                "n": 0,
                "base_pass": 0,
                "variant_pass": 0,
                "fixed": [],
                "new": [],
                "regressed": [],
                "unchanged": [],
            }
            for group in ("A", "B")
        },
        "spam_fn_by_subtype": {},
    }

    for item_id, item in base_items.items():
        variant_item = variant_items.get(item_id)
        if variant_item is None:
            continue

        if item["kind"] == "type":
            base_ok = item["true_type"] == item["pred_type"]
            variant_ok = variant_item["true_type"] == variant_item["pred_type"]
            if not base_ok and variant_ok:
                result["type"]["fixed"].append(_type_entry(item, item, variant_item))
            elif base_ok and not variant_ok:
                result["type"]["new"].append(_type_entry(item, item, variant_item))
            elif not base_ok:
                result["type"]["unchanged"].append(_type_entry(item, item, variant_item))

            base_fp = bool(item["pred_is_spam"])
            variant_fp = bool(variant_item["pred_is_spam"])
            if base_fp and not variant_fp:
                result["fp"]["fixed"].append(_fp_entry(item, item, variant_item))
            elif not base_fp and variant_fp:
                result["fp"]["new"].append(_fp_entry(item, item, variant_item))
            elif base_fp:
                result["fp"]["unchanged"].append(_fp_entry(item, item, variant_item))

        if item["kind"] == "spam" and item["true_is_spam"]:
            base_fn = not item["pred_is_spam"]
            variant_fn = not variant_item["pred_is_spam"]
            stats = result["spam_fn_by_subtype"].setdefault(
                item["subtype"],
                {
                    "n": 0,
                    "base_fn": 0,
                    "variant_fn": 0,
                    "fixed": 0,
                    "new": 0,
                    "unchanged": 0,
                },
            )
            stats["n"] += 1
            stats["base_fn"] += int(base_fn)
            stats["variant_fn"] += int(variant_fn)
            if base_fn and not variant_fn:
                stats["fixed"] += 1
                result["spam_fn"]["fixed"].append(_spam_entry(item, item, variant_item))
            elif not base_fn and variant_fn:
                stats["new"] += 1
                result["spam_fn"]["new"].append(_spam_entry(item, item, variant_item))
            elif base_fn:
                stats["unchanged"] += 1
                result["spam_fn"]["unchanged"].append(_spam_entry(item, item, variant_item))

        if item["kind"] == "mixed":
            group = "B" if item["true_is_spam"] else "A"
            group_result = result["mixed"][group]
            group_result["n"] += 1
            base_pass = _mixed_pass(item)
            variant_pass = _mixed_pass(variant_item)
            group_result["base_pass"] += int(base_pass)
            group_result["variant_pass"] += int(variant_pass)
            entry = _mixed_entry_pair(item, item, variant_item)
            if not base_pass and variant_pass:
                group_result["fixed"].append(entry)
            elif base_pass and not variant_pass:
                group_result["regressed"].append(entry)
            elif base_pass:
                group_result["unchanged"].append(entry)
    return result


def _specificity(metrics: dict) -> float:
    confusion = metrics["confusion"]
    denominator = confusion["tn"] + confusion["fp"]
    return confusion["tn"] / denominator if denominator else 0.0


def _mixed_group_counts(payload: dict) -> dict:
    groups = {"A": {"n": 0, "pass": 0}, "B": {"n": 0, "pass": 0}}
    for item in payload["items"]:
        if item.get("error") is not None or item["kind"] != "mixed":
            continue
        group = "B" if item["true_is_spam"] else "A"
        groups[group]["n"] += 1
        groups[group]["pass"] += int(_mixed_pass(item))
    return groups


def build_comparison(base_name: str, base: dict, variant_name: str, variant: dict) -> dict:
    base_metrics = build_metrics(base)
    variant_metrics = build_metrics(variant)
    type_pair = paired_type_correctness(base, variant)
    spam_pair = paired_spam_correctness(base, variant)
    mixed_b_pair = paired_mixed_b_correctness(base, variant)
    raw_p = [
        mcnemar_exact(type_pair["b"], type_pair["c"])["p"],
        mcnemar_exact(spam_pair["b"], spam_pair["c"])["p"],
        mcnemar_exact(mixed_b_pair["b"], mixed_b_pair["c"])["p"],
    ]
    adjusted_p = holm_bonferroni(raw_p)
    mcnemar = {
        "type": {**type_pair, "p_raw": raw_p[0], "p_holm": adjusted_p[0]},
        "spam": {**spam_pair, "p_raw": raw_p[1], "p_holm": adjusted_p[1]},
        "mixed_b": {**mixed_b_pair, "p_raw": raw_p[2], "p_holm": adjusted_p[2]},
    }
    base_mixed = _mixed_group_counts(base)
    variant_mixed = _mixed_group_counts(variant)
    rows = [
        (
            "Typ Accuracy (unique)",
            base_metrics["type_unique"]["accuracy"],
            variant_metrics["type_unique"]["accuracy"],
        ),
        (
            "Typ Balanced Accuracy (unique)",
            base_metrics["type_unique"]["balanced_accuracy"],
            variant_metrics["type_unique"]["balanced_accuracy"],
        ),
        (
            "Typ Accuracy (gewichtet)",
            base_metrics["type_weighted"]["accuracy"],
            variant_metrics["type_weighted"]["accuracy"],
        ),
        ("Spam Recall", base_metrics["spam"]["recall"], variant_metrics["spam"]["recall"]),
        (
            "Spam Precision",
            base_metrics["spam"]["precision"],
            variant_metrics["spam"]["precision"],
        ),
        ("Spam F1", base_metrics["spam"]["f1"], variant_metrics["spam"]["f1"]),
        (
            "FP-Rate",
            base_metrics["negatives"]["fp_rate"],
            variant_metrics["negatives"]["fp_rate"],
        ),
        (
            "FP-Anzahl",
            base_metrics["negatives"]["fp_type_items"],
            variant_metrics["negatives"]["fp_type_items"],
        ),
        (
            "Balanced Accuracy",
            base_metrics["balanced"]["accuracy"],
            variant_metrics["balanced"]["accuracy"],
        ),
        (
            "Balanced MCC",
            base_metrics["balanced"]["mcc"],
            variant_metrics["balanced"]["mcc"],
        ),
        (
            "Balanced Sensitivität",
            base_metrics["balanced"]["recall"],
            variant_metrics["balanced"]["recall"],
        ),
        (
            "Balanced Spezifität",
            _specificity(base_metrics["balanced"]),
            _specificity(variant_metrics["balanced"]),
        ),
        ("Mixed A Pass", base_mixed["A"]["pass"], variant_mixed["A"]["pass"]),
        ("Mixed B Pass", base_mixed["B"]["pass"], variant_mixed["B"]["pass"]),
    ]
    return {
        "base": base_name,
        "variant": variant_name,
        "metrics": [
            {
                "metric": label,
                "base": base_value,
                "variant": variant_value,
                "delta": variant_value - base_value,
            }
            for label, base_value, variant_value in rows
        ],
        "base_metrics": base_metrics,
        "variant_metrics": variant_metrics,
        "mcnemar": mcnemar,
        "clusters": cluster_deltas(base, variant),
        "mixed": {"base": base_mixed, "variant": variant_mixed},
    }


def _fmt(value: float) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:.4f}"


def _fmt_delta(value: float) -> str:
    if isinstance(value, int):
        return f"{value:+d}"
    return f"{value:+.4f}"


def comparison_markdown(comparison: dict) -> str:
    lines = [
        f"# Vergleich {comparison['base']} vs. {comparison['variant']}",
        "",
        "## Kennzahlen",
        "",
        "| Metrik | Baseline | Variante | Delta |",
        "|---|---:|---:|---:|",
    ]
    for row in comparison["metrics"]:
        lines.append(
            f"| {row['metric']} | {_fmt(row['base'])} | "
            f"{_fmt(row['variant'])} | {_fmt_delta(row['delta'])} |"
        )
    lines.extend(
        [
            "",
            "## McNemar",
            "",
            "| Endpunkt | b | c | p roh | p Holm |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, label in (
        ("type", "Typ"),
        ("spam", "Spam (balanced)"),
        ("mixed_b", "Mixed B"),
    ):
        stats = comparison["mcnemar"][key]
        lines.append(
            f"| {label} | {stats['b']} | {stats['c']} | "
            f"{stats['p_raw']:.6f} | {stats['p_holm']:.6f} |"
        )
    clusters = comparison["clusters"]
    lines.extend(
        [
            "",
            "## Fehlercluster",
            "",
            "| Cluster | behoben | neu | unverändert |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, label in (
        ("type", "Typfehler"),
        ("fp", "False Positives"),
        ("spam_fn", "Spam-FN"),
    ):
        lines.append(
            f"| {label} | {len(clusters[key]['fixed'])} | "
            f"{len(clusters[key]['new'])} | {len(clusters[key]['unchanged'])} |"
        )
    lines.extend(
        [
            "",
            "## Mixed",
            "",
            "| Gruppe | n | Baseline Pass | Variante Pass |",
            "|---|---:|---:|---:|",
        ]
    )
    for group in ("A", "B"):
        stats = clusters["mixed"][group]
        lines.append(
            f"| {group} | {stats['n']} | {stats['base_pass']} | {stats['variant_pass']} |"
        )
    lines.extend(["", "## False Positives der Variante", ""])
    new_fps = {item["id"] for item in clusters["fp"]["new"]}
    variant_fps = clusters["fp"]["new"] + clusters["fp"]["unchanged"]
    if variant_fps:
        for item in variant_fps:
            marker = "neu" if item["id"] in new_fps else "bestehend"
            lines.append(f"- [{marker}] [{item['id']}] {item['text']}")
    else:
        lines.append("_keine_")
    lines.extend(["", "## Neue Typfehler", ""])
    if clusters["type"]["new"]:
        for item in clusters["type"]["new"]:
            lines.append(
                f"- [{item['id']}] {item['true_type']}: "
                f"{item['base_pred']} -> {item['variant_pred']}: {item['text']}"
            )
    else:
        lines.append("_keine_")
    return "\n".join(lines) + "\n"


def write_outputs(comparison: dict, results_dir: Path) -> tuple[Path, Path]:
    base = comparison["base"]
    variant = comparison["variant"]
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"comparison_{base}_vs_{variant}.json"
    markdown_path = results_dir / f"comparison_{base}_vs_{variant}.md"
    json_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(comparison_markdown(comparison), encoding="utf-8")
    return json_path, markdown_path


def load_predictions(run: str) -> dict:
    path = RESULTS_DIR / f"predictions_{run}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _metric_value(comparison: dict, label: str) -> tuple[float | int, float | int]:
    row = next(row for row in comparison["metrics"] if row["metric"] == label)
    return row["base"], row["variant"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="baseline")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    base = load_predictions(args.base)
    variant = load_predictions(args.variant)
    comparison = build_comparison(args.base, base, args.variant, variant)
    out_dir = Path(args.out_dir) if args.out_dir else RESULTS_DIR
    json_path, markdown_path = write_outputs(comparison, out_dir)
    type_base, type_variant = _metric_value(comparison, "Typ Accuracy (unique)")
    recall_base, recall_variant = _metric_value(comparison, "Spam Recall")
    fp_base, fp_variant = _metric_value(comparison, "FP-Rate")
    print(
        f"{args.base} vs {args.variant}: "
        f"type {type_base:.4f} -> {type_variant:.4f}, "
        f"spam_recall {recall_base:.4f} -> {recall_variant:.4f}, "
        f"fp_rate {fp_base:.4f} -> {fp_variant:.4f}"
    )
    print(f"-> {json_path}")
    print(f"-> {markdown_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
