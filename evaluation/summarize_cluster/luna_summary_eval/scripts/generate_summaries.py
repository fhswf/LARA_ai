"""Generate Luna cluster summaries for the 50-cluster full evaluation.

The call path mirrors production: AsyncOpenAI Responses API, temperature 0,
structured ``ClusterSummary``, and Luna with reasoning disabled. Results are
cached by content hash, so re-runs are deterministic and free.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from openai import AsyncOpenAI

from backend.core.config import settings
from backend.models.models import ClusterSummary
from evaluation.summarize_cluster.luna_summary_eval.scripts.eval_common import (
    DATA_DIR,
    RESULTS_DIR,
    SUMMARIZER_MODEL,
    SUMMARIZER_REASONING_EFFORT,
    VARIANT_PROMPTS,
    JsonlCache,
    cache_key,
    filter_clusters,
    user_payload,
)

DEFAULT_RUN_DIR = RESULTS_DIR


def select_clusters(
    clusters: list[dict], cluster_ids: list[str] | None = None
) -> list[dict]:
    return sorted(
        filter_clusters(clusters, cluster_ids), key=lambda c: c["cluster_id"]
    )


def summary_cache_payload(
    variant: str, prompt: str, texts: list[str], reasoning_effort: str | None
) -> dict:
    """Cache payload including every request setting that can change output."""
    return {
        "intent": "summarize",
        "variant": variant,
        "prompt": prompt,
        "messages": texts,
        "reasoning_effort": reasoning_effort,
    }


async def summarize_one(
    client: AsyncOpenAI,
    system_prompt: str,
    texts: list[str],
    *,
    model: str,
    reasoning_effort: str | None,
) -> tuple[str, int, int, str]:
    extra: dict[str, object] = {}
    if reasoning_effort is not None:
        extra["reasoning"] = {"effort": reasoning_effort}
    response = await client.responses.parse(
        model=model,
        temperature=0,
        text_format=ClusterSummary,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload(texts)},
        ],
        **extra,
    )
    return (
        response.output_parsed.summary,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response.model,
    )


def _load_existing(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    entries = json.loads(path.read_text(encoding="utf-8"))
    return {(e["cluster_id"], e["variant"]): e for e in entries}


async def run(
    variants: list[str],
    *,
    model: str = SUMMARIZER_MODEL,
    reasoning_effort: str | None = SUMMARIZER_REASONING_EFFORT,
    results_dir: Path = DEFAULT_RUN_DIR,
    limit: int | None = None,
    cluster_ids: list[str] | None = None,
) -> None:
    data = json.loads((DATA_DIR / "eval_clusters.json").read_text(encoding="utf-8"))
    for variant in variants:
        if variant not in VARIANT_PROMPTS:
            raise ValueError(f"unknown variant: {variant}")
    if not settings.litellm_api_key or not settings.litellm_base_url:
        raise SystemExit("LITELLM_API_KEY and LITELLM_BASE_URL must be set")
    client = AsyncOpenAI(
        api_key=settings.litellm_api_key, base_url=settings.litellm_base_url
    )
    cache = JsonlCache(results_dir / "cache" / "summaries.jsonl")
    out_path = results_dir / "summaries.json"
    store = _load_existing(out_path)
    clusters = select_clusters(data["clusters"], cluster_ids=cluster_ids)
    if limit is not None:
        clusters = clusters[:limit]

    for variant in variants:
        prompt = VARIANT_PROMPTS[variant]
        for cluster in clusters:
            texts = [m["text"] for m in cluster["messages"]]
            payload = summary_cache_payload(
                variant, prompt, texts, reasoning_effort
            )
            key = cache_key(model, payload)
            hit = cache.get(key)
            if hit is not None:
                summary = hit["summary"]
                in_tok, out_tok = hit["input_tokens"], hit["output_tokens"]
                response_model = hit["response_model"]
                cached = True
            else:
                summary, in_tok, out_tok, response_model = await summarize_one(
                    client,
                    prompt,
                    texts,
                    model=model,
                    reasoning_effort=reasoning_effort,
                )
                cache.put(
                    key,
                    {
                        "summary": summary,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "response_model": response_model,
                        "cluster_id": cluster["cluster_id"],
                        "variant": variant,
                        "reasoning_effort": reasoning_effort,
                    },
                )
                cached = False
            store[(cluster["cluster_id"], variant)] = {
                "cluster_id": cluster["cluster_id"],
                "variant": variant,
                "summary": summary,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "response_model": response_model,
                "reasoning_effort": reasoning_effort,
                "cached": cached,
            }
            flag = "cached" if cached else "API"
            print(f"[{variant}] {cluster['cluster_id']} ({cluster['size']}) -> {flag}")

    entries = [store[key] for key in sorted(store)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{len(entries)} entries -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=["v1", "v2"])
    parser.add_argument("--model", default=SUMMARIZER_MODEL)
    parser.add_argument("--reasoning-effort", default=SUMMARIZER_REASONING_EFFORT)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cluster-ids", nargs="+", default=None)
    args = parser.parse_args()
    asyncio.run(
        run(
            args.variants,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            results_dir=args.results_dir,
            limit=args.limit,
            cluster_ids=args.cluster_ids,
        )
    )


if __name__ == "__main__":
    main()
