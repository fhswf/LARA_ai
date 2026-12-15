"""Offline-cache-free latency study for the embedding model candidates.

Measures end-to-end latency of 100 unique datensatz_A texts over the
LiteLLM/OpenAI-compatible proxy. The production batching (64 texts) is kept
fixed for all models. No embedding cache is used.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from openai import AsyncOpenAI

from backend.core.config import settings
from evaluation.embedding_model_study.scripts.study_common import (
    CANDIDATES,
    DATASET_PATH,
    RESULTS_DIR,
)
from evaluation.threshold_calibration.scripts.calib_common import load_dataset

OUT_DIR = RESULTS_DIR / "latency"
DEFAULT_N_TEXTS = 100
DEFAULT_REPETITIONS = 5
DEFAULT_SEED = 42
REQUEST_TIMEOUT_SECONDS = 30.0
PAUSE_BETWEEN_MODELS_SECONDS = 0.2


def choose_unique_texts(
    messages: list[dict],
    *,
    n_texts: int = DEFAULT_N_TEXTS,
    seed: int = DEFAULT_SEED,
) -> list[dict]:
    """Choose a deterministic sample of unique, non-empty message texts."""
    by_text: dict[str, dict] = {}
    for message in messages:
        text = str(message.get("text", "")).strip()
        if text and text not in by_text:
            by_text[text] = message
    if len(by_text) < n_texts:
        raise ValueError(f"only {len(by_text)} unique non-empty texts available")
    ordered = sorted(by_text.values(), key=lambda message: str(message["id"]))
    rng = random.Random(seed)
    return rng.sample(ordered, n_texts)


def split_batches(texts: list[str], batch_size: int) -> list[list[str]]:
    """Split texts into production-sized batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    return [texts[start : start + batch_size] for start in range(0, len(texts), batch_size)]


async def measure_batch(
    client: AsyncOpenAI,
    model: str,
    texts: list[str],
    *,
    timeout: float = REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Measure one embeddings request without cache or retries."""
    started = time.perf_counter_ns()
    try:
        response = await asyncio.wait_for(
            client.embeddings.create(model=model, input=texts),
            timeout=timeout,
        )
        latency_ms = (time.perf_counter_ns() - started) / 1_000_000
        if not response.data:
            raise RuntimeError("embedding response contains no data")
        return {
            "latency_ms": latency_ms,
            "status": "ok",
            "dimension": len(response.data[0].embedding),
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001 — latency failures must be recorded
        latency_ms = (time.perf_counter_ns() - started) / 1_000_000
        return {
            "latency_ms": latency_ms,
            "status": "error",
            "dimension": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean_ms": None,
            "median_ms": None,
            "min_ms": None,
            "max_ms": None,
            "std_ms": None,
            "p95_ms": None,
        }
    ordered = sorted(values)
    p95_index = max(0, min(len(ordered) - 1, round(0.95 * (len(ordered) - 1))))
    return {
        "count": len(values),
        "mean_ms": round(float(statistics.mean(values)), 3),
        "median_ms": round(float(statistics.median(values)), 3),
        "min_ms": round(min(values), 3),
        "max_ms": round(max(values), 3),
        "std_ms": round(float(statistics.pstdev(values)), 3),
        "p95_ms": round(ordered[p95_index], 3),
    }


def summarize(
    batch_rows: list[dict],
    run_rows: list[dict],
    candidates: dict[str, int],
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for model, expected_dim in candidates.items():
        model_batches = [
            row for row in batch_rows if row["model"] == model and row["status"] == "ok"
        ]
        model_runs = [
            row for row in run_rows if row["model"] == model and row["status"] == "ok"
        ]
        batch_values = [float(row["latency_ms"]) for row in model_batches]
        run_values = [float(row["total_ms"]) for row in model_runs]
        per_text_values = [
            float(row["total_ms"]) / int(row["n_texts"]) for row in model_runs
        ]
        summary[model] = {
            "expected_dimension": expected_dim,
            "batch": _stats(batch_values),
            "run": _stats(run_values),
            "ms_per_text_mean": round(statistics.mean(per_text_values), 3)
            if per_text_values
            else None,
            "ms_per_text_median": round(statistics.median(per_text_values), 3)
            if per_text_values
            else None,
            "errors": sum(
                row["status"] == "error" for row in batch_rows if row["model"] == model
            ),
        }
    return summary


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _plot(summary: dict[str, dict[str, Any]], batch_rows: list[dict], sample: list[dict]) -> None:
    models = list(summary)
    fig, axis = plt.subplots(figsize=(9, 4))
    data = [
        [
            float(row["latency_ms"])
            for row in batch_rows
            if row["model"] == model and row["status"] == "ok"
        ]
        for model in models
    ]
    axis.boxplot(data, tick_labels=models, showmeans=True)
    axis.set_ylabel("Batch-Latenz (ms)")
    axis.set_title("Embedding-Latenz: 100 Texte, Batch-Größe 64")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "latency_boxplot.png", dpi=130)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 4))
    means = [summary[model]["run"]["mean_ms"] or 0.0 for model in models]
    axis.bar(models, means, color="tab:blue")
    axis.set_ylabel("Mittlere Zeit für 100 Texte (ms)")
    axis.set_title("Gesamtlatenz pro 100 Texte")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "latency_100_texts.png", dpi=130)
    plt.close(fig)


async def run_study(
    *,
    n_texts: int = DEFAULT_N_TEXTS,
    repetitions: int = DEFAULT_REPETITIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    messages = load_dataset(DATASET_PATH)
    sample = choose_unique_texts(messages, n_texts=n_texts, seed=seed)
    texts = [str(message["text"]).strip() for message in sample]
    batch_size = settings.embedding_batch_size
    batches = split_batches(texts, batch_size)
    candidates = {candidate.model_id: candidate.expected_dim for candidate in CANDIDATES}

    sample_payload = {
        "seed": seed,
        "n_texts": n_texts,
        "batch_size": batch_size,
        "ids": [message["id"] for message in sample],
        "text_sha256": hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest(),
        "char_lengths": {
            "min": min(len(text) for text in texts),
            "mean": round(sum(len(text) for text in texts) / len(texts), 2),
            "max": max(len(text) for text in texts),
        },
    }
    (OUT_DIR / "latency_sample_ids.json").write_text(
        json.dumps(sample_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    client = AsyncOpenAI(
        api_key=settings.litellm_api_key,
        base_url=settings.litellm_base_url,
    )
    batch_rows: list[dict] = []
    run_rows: list[dict] = []
    model_order = [candidate.model_id for candidate in CANDIDATES]
    try:
        for model in model_order:
            warmup = await measure_batch(client, model, [texts[0]])
            print(f"warmup {model}: {warmup['status']} {warmup['latency_ms']:.1f} ms")

        for repetition in range(1, repetitions + 1):
            order = model_order[:]
            random.Random(seed * 1000 + repetition).shuffle(order)
            for model in order:
                run_started = time.perf_counter_ns()
                successful = True
                for batch_index, batch in enumerate(batches, start=1):
                    result = await measure_batch(client, model, batch)
                    row = {
                        "model": model,
                        "repetition": repetition,
                        "batch_index": batch_index,
                        "n_texts": len(batch),
                        "latency_ms": round(float(result["latency_ms"]), 3),
                        "status": result["status"],
                        "dimension": result["dimension"],
                        "error": result["error"],
                        "model_order": ",".join(order),
                    }
                    batch_rows.append(row)
                    if result["status"] != "ok":
                        successful = False
                    print(
                        f"rep {repetition} {model} batch {batch_index}: "
                        f"{result['status']} {result['latency_ms']:.1f} ms"
                    )
                run_rows.append(
                    {
                        "model": model,
                        "repetition": repetition,
                        "n_texts": len(texts),
                        "total_ms": round(
                            (time.perf_counter_ns() - run_started) / 1_000_000, 3
                        ),
                        "status": "ok" if successful else "error",
                    }
                )
                await asyncio.sleep(PAUSE_BETWEEN_MODELS_SECONDS)
    finally:
        await client.close()

    summary = summarize(batch_rows, run_rows, candidates)
    result = {
        "sample": sample_payload,
        "repetitions": repetitions,
        "models": summary,
        "batch_rows": batch_rows,
        "run_rows": run_rows,
    }
    (OUT_DIR / "latency_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(
        OUT_DIR / "latency_runs.csv",
        batch_rows,
        [
            "model", "repetition", "batch_index", "n_texts", "latency_ms",
            "status", "dimension", "error", "model_order",
        ],
    )
    _write_csv(
        OUT_DIR / "latency_summary.csv",
        [
            {
                "model": model,
                "expected_dimension": values["expected_dimension"],
                "batch_count": values["batch"]["count"],
                "batch_mean_ms": values["batch"]["mean_ms"],
                "batch_median_ms": values["batch"]["median_ms"],
                "batch_min_ms": values["batch"]["min_ms"],
                "batch_max_ms": values["batch"]["max_ms"],
                "batch_std_ms": values["batch"]["std_ms"],
                "batch_p95_ms": values["batch"]["p95_ms"],
                "run_count": values["run"]["count"],
                "run_mean_ms": values["run"]["mean_ms"],
                "run_median_ms": values["run"]["median_ms"],
                "run_min_ms": values["run"]["min_ms"],
                "run_max_ms": values["run"]["max_ms"],
                "run_std_ms": values["run"]["std_ms"],
                "ms_per_text_mean": values["ms_per_text_mean"],
                "ms_per_text_median": values["ms_per_text_median"],
                "errors": values["errors"],
            }
            for model, values in summary.items()
        ],
        [
            "model", "expected_dimension", "batch_count", "batch_mean_ms",
            "batch_median_ms", "batch_min_ms", "batch_max_ms", "batch_std_ms",
            "batch_p95_ms", "run_count", "run_mean_ms", "run_median_ms",
            "run_min_ms", "run_max_ms", "run_std_ms", "ms_per_text_mean",
            "ms_per_text_median", "errors",
        ],
    )
    _plot(summary, batch_rows, sample)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-texts", type=int, default=DEFAULT_N_TEXTS)
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    result = asyncio.run(
        run_study(
            n_texts=args.n_texts,
            repetitions=args.repetitions,
            seed=args.seed,
        )
    )
    for model, values in result["models"].items():
        print(
            f"{model}: batch_mean={values['batch']['mean_ms']} ms, "
            f"run_mean={values['run']['mean_ms']} ms, "
            f"ms/text={values['ms_per_text_mean']}"
        )
    print(f"Outputs: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
