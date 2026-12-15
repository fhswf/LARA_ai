"""Aggregate Luna summaries and judgments into rubric-2 metrics."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from typing import Any, cast

from evaluation.summarize_cluster.luna_summary_eval.scripts.eval_common import (
    DATA_DIR,
    DIMENSIONS,
    JUDGE_MODELS,
    RESULTS_DIR,
    SUMMARIZER_MODEL,
    SUMMARIZER_REASONING_EFFORT,
    VARIANT_PROMPTS,
    exact_agreement,
    filter_clusters,
    length_metrics,
    mean_abs_diff,
    spearman,
    within_one_agreement,
)
from evaluation.summarize_cluster.luna_summary_eval.scripts.run_judges import (
    judgments_path,
)


def validate_summaries(
    clusters: list[dict],
    summaries: list[dict],
    *,
    variant: str = "v1",
    model: str = SUMMARIZER_MODEL,
    reasoning_effort: str = SUMMARIZER_REASONING_EFFORT,
) -> list[dict]:
    """Validate a complete run of one variant and return summaries by cluster."""
    expected = {cluster["cluster_id"] for cluster in clusters}
    selected = [entry for entry in summaries if entry.get("variant") == variant]
    ids = [entry["cluster_id"] for entry in selected]
    if set(ids) != expected or len(ids) != len(expected):
        missing = sorted(expected - set(ids))
        extra = sorted(set(ids) - expected)
        raise ValueError(
            f"Summaries do not match clusters: missing={missing}, unknown={extra}, "
            f"duplicates={len(ids) - len(set(ids))}"
        )
    for entry in selected:
        if entry.get("response_model") != model:
            raise ValueError(
                f"{entry['cluster_id']}: response_model "
                f"{entry.get('response_model')!r} != {model!r}"
            )
        if entry.get("reasoning_effort") != reasoning_effort:
            raise ValueError(
                f"{entry['cluster_id']}: reasoning_effort "
                f"{entry.get('reasoning_effort')!r} != {reasoning_effort!r}"
            )
    return sorted(selected, key=lambda entry: entry["cluster_id"])


def validate_judgments(
    clusters: list[dict],
    judgments: list[dict],
    *,
    judges: tuple[str, ...] = JUDGE_MODELS,
) -> None:
    """Require exactly one complete rubric-2 judgment per cluster and judge."""
    expected = {cluster["cluster_id"] for cluster in clusters}
    known_judges = set(judges)
    for entry in judgments:
        if entry.get("judge") not in known_judges:
            raise ValueError(f"unknown judge: {entry.get('judge')!r}")
        if entry.get("rubric_version") != 2:
            raise ValueError(
                f"{entry.get('cluster_id')} / {entry.get('judge')}: "
                f"rubric_version {entry.get('rubric_version')!r} != 2"
            )
        if set(entry.get("scores", {})) != set(DIMENSIONS):
            raise ValueError(
                f"{entry.get('cluster_id')} / {entry.get('judge')}: score keys "
                f"do not match rubric"
            )
        if not isinstance(entry.get("halluzination"), bool):
            raise TypeError(
                f"{entry.get('cluster_id')} / {entry.get('judge')}: "
                "halluzination must be bool"
            )
        if not isinstance(entry.get("begruendung"), str) or not entry[
            "begruendung"
        ].strip():
            raise ValueError(
                f"{entry.get('cluster_id')} / {entry.get('judge')}: "
                "begruendung missing"
            )

    for judge in judges:
        ids = [entry["cluster_id"] for entry in judgments if entry["judge"] == judge]
        if set(ids) != expected or len(ids) != len(expected):
            missing = sorted(expected - set(ids))
            extra = sorted(set(ids) - expected)
            raise ValueError(
                f"{judge}: judgments do not match clusters: missing={missing}, "
                f"unknown={extra}, duplicates={len(ids) - len(set(ids))}"
            )


def per_cluster_metrics(
    cluster: dict,
    summary: dict,
    judgments: list[dict],
) -> dict:
    lm = length_metrics(summary["summary"])
    row = {
        "cluster_id": cluster["cluster_id"],
        "topic_label": cluster["topic_label"],
        "size": cluster["size"],
        "band": _band(cluster["size"]),
        "summary": summary["summary"],
        "len_chars": lm["chars"],
        "len_words": lm["words"],
        "len_sentences": lm["sentences"],
        "len_one_sentence": lm["one_sentence"],
        "len_short_ok": lm["short_ok"],
        "len_short_ok_25": lm["short_ok_25"],
        "len_short_ok_30": lm["short_ok_30"],
        "halluzination_any": any(entry["halluzination"] for entry in judgments),
        "halluzination_all": (
            all(entry["halluzination"] for entry in judgments)
            if judgments
            else None
        ),
    }
    for dim in DIMENSIONS:
        values = [entry["scores"][dim] for entry in judgments]
        row[f"judge_mean_{dim}"] = sum(values) / len(values) if values else None
        for judge in JUDGE_MODELS:
            match = next(
                (entry for entry in judgments if entry["judge"] == judge), None
            )
            row[f"judge_{judge.split('/')[-1]}_{dim}"] = (
                match["scores"][dim] if match else None
            )
    return row


def _band(size: int) -> str:
    if size <= 3:
        return "2-3"
    if size <= 5:
        return "4-5"
    if size <= 7:
        return "6-7"
    return "8"


def aggregate_values(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    ordered = sorted(values)
    n = len(ordered)
    median = (
        ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    )
    return {
        "n": n,
        "mean": sum(ordered) / n,
        "median": median,
        "min": ordered[0],
        "max": ordered[-1],
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _nan_mean(values: list[float]) -> float:
    valid = [value for value in values if not math.isnan(value)]
    return sum(valid) / len(valid) if valid else float("nan")


def agreement_report(
    judgments: list[dict], judges: tuple[str, ...] = JUDGE_MODELS
) -> dict:
    """Pairwise judge agreement, averaged over all pairs of the given judges."""
    by_judge = {
        judge: {entry["cluster_id"]: entry for entry in judgments if entry["judge"] == judge}
        for judge in judges
    }
    pair_reports: dict[str, dict] = {}
    for first, second in itertools.combinations(judges, 2):
        common = sorted(set(by_judge[first]) & set(by_judge[second]))
        if not common:
            continue
        dims: dict[str, dict] = {}
        for dim in DIMENSIONS:
            a = [by_judge[first][cluster_id]["scores"][dim] for cluster_id in common]
            b = [by_judge[second][cluster_id]["scores"][dim] for cluster_id in common]
            dims[dim] = {
                "exact": exact_agreement(a, b),
                "within_one": within_one_agreement(a, b),
                "mad": mean_abs_diff(a, b),
                "spearman": spearman(a, b),
            }
        ha = [
            1 if by_judge[first][cluster_id]["halluzination"] else 0
            for cluster_id in common
        ]
        hb = [
            1 if by_judge[second][cluster_id]["halluzination"] else 0
            for cluster_id in common
        ]
        dims["halluzination"] = {
            "exact_agreement": exact_agreement(ha, hb),
            "n": len(common),
        }
        pair_reports[f"{first}|{second}"] = dims
    if not pair_reports:
        raise ValueError("no clusters judged by at least one judge pair")

    report: dict = {}
    for dim in DIMENSIONS:
        entries = [pair_reports[name][dim] for name in pair_reports]
        report[dim] = {
            "exact": _mean([entry["exact"] for entry in entries]),
            "within_one": _mean([entry["within_one"] for entry in entries]),
            "mad": _mean([entry["mad"] for entry in entries]),
            "spearman": _nan_mean([entry["spearman"] for entry in entries]),
            "pairs": {name: pair_reports[name][dim] for name in pair_reports},
        }

    present = [judge for judge in judges if by_judge[judge]]
    common_all = sorted(set.intersection(*(set(by_judge[judge]) for judge in present)))
    flagged = {
        cluster_id: [
            by_judge[judge][cluster_id]["halluzination"] for judge in present
        ]
        for cluster_id in common_all
    }
    report["halluzination"] = {
        "exact_agreement": _mean(
            [
                pair_reports[name]["halluzination"]["exact_agreement"]
                for name in pair_reports
            ]
        ),
        "n_flagged_any": sum(1 for flags in flagged.values() if any(flags)),
        "n_flagged_all": sum(1 for flags in flagged.values() if all(flags)),
        "n": len(common_all),
    }
    return report


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def band_summary(rows: list[dict]) -> dict:
    result = {}
    for band in ("2-3", "4-5", "6-7", "8"):
        band_rows = [row for row in rows if row["band"] == band]
        if not band_rows:
            continue
        result[band] = {"n": len(band_rows)}
        for key in (
            "len_words",
            "len_chars",
            "len_sentences",
            "judge_mean_abdeckung",
            "judge_mean_praegnanz",
            "judge_mean_thema_treue",
            "judge_mean_erfindungsfreiheit",
            "judge_mean_sprache",
        ):
            values = [row[key] for row in band_rows if row.get(key) is not None]
            if values:
                result[band][key] = aggregate_values([float(value) for value in values])
        result[band]["short_ok_rate"] = (
            sum(1 for row in band_rows if row.get("len_short_ok")) / len(band_rows)
        )
        result[band]["short_ok_25_rate"] = (
            sum(1 for row in band_rows if row.get("len_short_ok_25")) / len(band_rows)
        )
        result[band]["short_ok_30_rate"] = (
            sum(1 for row in band_rows if row.get("len_short_ok_30")) / len(band_rows)
        )
        result[band]["one_sentence_rate"] = (
            sum(1 for row in band_rows if row.get("len_one_sentence")) / len(band_rows)
        )
        result[band]["halluzination_rate_any"] = (
            sum(1 for row in band_rows if row.get("halluzination_any")) / len(band_rows)
        )
    return result


def build_metrics(
    clusters: list[dict],
    summaries: list[dict],
    judgments: list[dict],
    *,
    variant: str = "v1",
) -> dict:
    selected = validate_summaries(clusters, summaries, variant=variant)
    validate_judgments(clusters, judgments)
    clusters_by_id = {cluster["cluster_id"]: cluster for cluster in clusters}
    rows = [
        per_cluster_metrics(
            clusters_by_id[entry["cluster_id"]],
            entry,
            [j for j in judgments if j["cluster_id"] == entry["cluster_id"]],
        )
        for entry in selected
    ]

    overall: dict[str, object] = {"n": len(rows)}
    for key in ("len_words", "len_chars", "len_sentences"):
        overall[key] = aggregate_values([float(row[key]) for row in rows])
    overall["short_ok_rate"] = sum(1 for row in rows if row["len_short_ok"]) / len(rows)
    overall["short_ok_25_rate"] = (
        sum(1 for row in rows if row["len_short_ok_25"]) / len(rows)
    )
    overall["short_ok_30_rate"] = (
        sum(1 for row in rows if row["len_short_ok_30"]) / len(rows)
    )
    overall["one_sentence_rate"] = (
        sum(1 for row in rows if row["len_one_sentence"]) / len(rows)
    )
    overall["halluzination_rate_any"] = (
        sum(1 for row in rows if row["halluzination_any"]) / len(rows)
    )
    overall["halluzination_rate_all"] = (
        sum(1 for row in rows if row["halluzination_all"]) / len(rows)
    )
    for dim in DIMENSIONS:
        overall[f"judge_mean_{dim}"] = aggregate_values(
            [float(row[f"judge_mean_{dim}"]) for row in rows]
        )

    return cast(
        dict,
        _json_safe(
            {
                "variant": variant,
                "rubric_version": 2,
                "n_clusters": len(rows),
                "judges": list(JUDGE_MODELS),
                "overall": overall,
                "bands": band_summary(rows),
                "agreement": agreement_report(judgments, judges=JUDGE_MODELS),
                "clusters": rows,
            }
        ),
    )


def metrics_path(
    variant: str,
    results_dir: Path = RESULTS_DIR,
) -> Path:
    return results_dir / f"metrics_{variant}.json"


def write_metrics(
    metrics: dict,
    results_dir: Path = RESULTS_DIR,
    *,
    variant: str = "v1",
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = metrics_path(variant, results_dir)
    out_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    columns = list(metrics["clusters"][0])
    csv_path = out_path.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(metrics["clusters"])
    print(f"{len(metrics['clusters'])} clusters -> {out_path} and {csv_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="v1", choices=sorted(VARIANT_PROMPTS))
    parser.add_argument("--cluster-ids", nargs="+", default=None)
    args = parser.parse_args()

    data = json.loads((DATA_DIR / "eval_clusters.json").read_text(encoding="utf-8"))
    clusters = filter_clusters(data["clusters"], args.cluster_ids)
    summaries = json.loads((RESULTS_DIR / "summaries.json").read_text(encoding="utf-8"))
    judgments = json.loads(
        judgments_path(args.variant).read_text(encoding="utf-8")
    )
    metrics = build_metrics(
        clusters,
        summaries,
        judgments,
        variant=args.variant,
    )
    write_metrics(
        metrics,
        variant=args.variant,
    )


if __name__ == "__main__":
    main()
