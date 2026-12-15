"""Summarize unique latency/token measurements for the full 1,864 run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evaluation.classify_message.scripts import full_common as fc


def _fmt(value: float | None) -> str:
    return f"{value:.0f}" if value is not None else "n/a"


def summary_markdown(summary: dict, run: str) -> str:
    lines = [
        f"# Latenz und Tokens – {run}",
        "",
        "Dedupliziert: 300 Negativ-Predictions werden auch für die 300",
        "überlappenden Typ-Texte verwendet, zählen aber nur einmal.",
        "",
        "| Teilmenge | n | Mean | p50 | p95 | p99 | Max | Timeouts | Input-Tok | Output-Tok | Reasoning-Tok | Total-Tok |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "combined": "kombiniert (unique)",
        "new": "neue 964 Calls",
        "reused": "reused 600",
    }
    for key in ("combined", "new", "reused"):
        block = summary[key]
        latency = block["latency"]
        tokens = block["tokens"]
        lines.append(
            f"| {labels[key]} | {latency['n_calls']} | "
            f"{_fmt(latency['mean_ms'])} | {_fmt(latency['p50_ms'])} | "
            f"{_fmt(latency['p95_ms'])} | {_fmt(latency['p99_ms'])} | "
            f"{_fmt(latency['max_ms'])} | {latency['n_timeouts']} | "
            f"{tokens['input_tokens']} | {tokens['output_tokens']} | "
            f"{tokens['reasoning_tokens']} | {tokens['total_tokens']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out-dir", default=str(fc.FULL_RESULTS_DIR))
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    summary = fc.measured_summary(payload["items"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"latency_{args.run}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / f"latency_{args.run}.md").write_text(
        summary_markdown(summary, args.run), encoding="utf-8"
    )
    combined = summary["combined"]["latency"]
    print(
        f"unique calls={combined['n_calls']} "
        f"mean={_fmt(combined['mean_ms'])}ms p95={_fmt(combined['p95_ms'])}ms "
        f"timeouts={combined['n_timeouts']} -> {out_dir}/latency_{args.run}.json"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
