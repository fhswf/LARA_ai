"""Blind rubric judging of the Luna summaries.

Judges see only the gold topic label, the original messages, and the summary,
never the prompt variant or prompt text. Judge 1 runs through the LiteLLM API
with JSON mode; the manual judges use the exported batch prompts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import openai
from openai import AsyncOpenAI

from backend.core.config import settings
from evaluation.summarize_cluster.luna_summary_eval.scripts.eval_common import (
    API_JUDGE_MODELS,
    DATA_DIR,
    DIMENSIONS,
    RESULTS_DIR,
    VARIANT_PROMPTS,
    JsonlCache,
    cache_key,
    extract_json_object,
    user_payload,
)

RUBRIC_V2_SYSTEM = (
    "Du bist ein strenger, fairer Gutachter für automatisch erzeugte Zusammenfassungen "
    "studentischer Rückmeldungen aus einer Vorlesung. Du siehst das Gold-Thema (topic_label), "
    "die Original-Nachrichten eines Clusters und eine Zusammenfassung. "
    "Bewerte die Zusammenfassung auf fünf Dimensionen mit ganzen Zahlen von 1 (schlecht) "
    "bis 5 (sehr gut):\n"
    "- thema_treue: Trifft die Zusammenfassung das gemeinsame Thema der Nachrichten?\n"
    "- abdeckung: Erfasst sie alle wesentlichen, unterschiedlichen Anliegen der Nachrichten? "
    "5 = alle klar erkennbaren Anliegen, 1 = zentrale Anliegen fehlen.\n"
    "- praegnanz: Ist sie knapp und ohne Füllwörter oder Doppelungen? Satz oder Stichpunkte "
    "sind erlaubt; maximal 30 Wörtern. 5 = sehr knapp und klar, 1 = weitschweifig.\n"
    "- erfindungsfreiheit: Steht alles in den Nachrichten? 5 = vollständig quellentreu, "
    "1 = klare Erfindungen.\n"
    "- sprache: Korrektes, natürliches Deutsch?\n"
    "Setze zusätzlich halluzination=true, wenn die Zusammenfassung Inhalte erfindet, die nicht "
    "in den Nachrichten stehen; sonst false. "
    'Antworte ausschließlich mit einem JSON-Objekt mit den Schlüsseln "thema_treue", '
    '"abdeckung", "praegnanz", "erfindungsfreiheit", "sprache", "halluzination", "begruendung" '
    "(begruendung: max. 2 kurze deutsche Sätze). "
    "Die Zusammenfassung stammt aus einem automatischen System; bewerte nur ihren Inhalt."
)

RUBRIC_VERSION = 2
JUDGE_SYSTEM = RUBRIC_V2_SYSTEM

_JUDGMENT_KEYS = (*DIMENSIONS, "halluzination", "begruendung")


def build_judge_payload(
    topic_label: str,
    texts: list[str],
    summary: str,
) -> dict:
    user = (
        f"GOLD-THEMA: {topic_label}\n\n"
        "NACHRICHTEN:\n"
        + user_payload(texts)
        + "\n\nZU BEWERTENDE ZUSAMMENFASSUNG:\n"
        + f'"{summary}"'
    )
    return {"system": JUDGE_SYSTEM, "user": user}


def validate_judgment(data: dict) -> dict:
    missing = [key for key in _JUDGMENT_KEYS if key not in data]
    if missing:
        raise ValueError(f"judgment misses keys: {missing}")
    for dim in DIMENSIONS:
        value = data[dim]
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 5:
            raise ValueError(f"{dim}: expected int 1..5, got {value!r}")
    if not isinstance(data["halluzination"], bool):
        raise TypeError(f"halluzination: expected bool, got {data['halluzination']!r}")
    if not isinstance(data["begruendung"], str) or not data["begruendung"].strip():
        raise ValueError("begruendung: expected non-empty string")
    return {key: data[key] for key in _JUDGMENT_KEYS}


async def judge_one(
    client: AsyncOpenAI,
    model: str,
    topic_label: str,
    texts: list[str],
    summary: str,
) -> tuple[dict, int, int, str]:
    payload = build_judge_payload(topic_label, texts, summary)
    messages = [
        {"role": "system", "content": payload["system"]},
        {"role": "user", "content": payload["user"]},
    ]
    try:
        response = await client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=messages,
        )
    except openai.BadRequestError:
        response = await client.chat.completions.create(
            model=model, temperature=0, messages=messages
        )
    data = extract_json_object(response.choices[0].message.content or "")
    judgment = validate_judgment(data)
    usage = response.usage
    return judgment, usage.prompt_tokens, usage.completion_tokens, response.model


def select_summaries(
    summaries: list[dict], variant: str, cluster_ids: list[str] | None = None
) -> list[dict]:
    selected = [entry for entry in summaries if entry["variant"] == variant]
    if cluster_ids:
        requested = set(cluster_ids)
        known = {entry["cluster_id"] for entry in selected}
        missing = sorted(requested - known)
        if missing:
            raise ValueError(f"unknown cluster ids: {missing}")
        selected = [
            entry for entry in selected if entry["cluster_id"] in requested
        ]
    return sorted(selected, key=lambda entry: entry["cluster_id"])


def judgments_path(
    variant: str,
    results_dir: Path = RESULTS_DIR,
) -> Path:
    return results_dir / f"judgments_{variant}.json"


async def run(
    limit: int | None,
    judges: list[str],
    variant: str,
    cluster_ids: list[str] | None = None,
    results_dir: Path = RESULTS_DIR,
) -> None:
    data = json.loads((DATA_DIR / "eval_clusters.json").read_text(encoding="utf-8"))
    clusters = {cluster["cluster_id"]: cluster for cluster in data["clusters"]}
    summaries = select_summaries(
        json.loads((results_dir / "summaries.json").read_text(encoding="utf-8")),
        variant,
        cluster_ids=cluster_ids,
    )
    if limit:
        summaries = summaries[:limit]
    if not settings.litellm_api_key or not settings.litellm_base_url:
        raise SystemExit("LITELLM_API_KEY and LITELLM_BASE_URL must be set")
    client = AsyncOpenAI(
        api_key=settings.litellm_api_key, base_url=settings.litellm_base_url
    )
    cache = JsonlCache(results_dir / "cache" / "judgments.jsonl")
    out_path = judgments_path(variant, results_dir)
    store: dict[tuple[str, str], dict] = {}
    if out_path.exists():
        for entry in json.loads(out_path.read_text(encoding="utf-8")):
            store[(entry["cluster_id"], entry["judge"])] = entry

    for summary_entry in summaries:
        cluster = clusters[summary_entry["cluster_id"]]
        texts = [message["text"] for message in cluster["messages"]]
        for judge in judges:
            payload = {
                "intent": "judge_rubric",
                "rubric_version": RUBRIC_VERSION,
                "topic_label": cluster["topic_label"],
                "messages": texts,
                "summary": summary_entry["summary"],
            }
            key = cache_key(judge, payload)
            hit = cache.get(key)
            if hit is not None:
                scores = hit["scores"]
                halluzination = hit["halluzination"]
                begruendung = hit["begruendung"]
                in_tok = hit["input_tokens"]
                out_tok = hit["output_tokens"]
                model = hit["response_model"]
                cached = True
            else:
                result = await judge_one(
                    client,
                    judge,
                    cluster["topic_label"],
                    texts,
                    summary_entry["summary"],
                )
                judgment, in_tok, out_tok, model = result
                scores = {dim: judgment[dim] for dim in DIMENSIONS}
                halluzination = judgment["halluzination"]
                begruendung = judgment["begruendung"]
                cache.put(
                    key,
                    {
                        "scores": scores,
                        "halluzination": halluzination,
                        "begruendung": begruendung,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "response_model": model,
                        "cluster_id": cluster["cluster_id"],
                        "judge": judge,
                        "rubric_version": RUBRIC_VERSION,
                    },
                )
                cached = False
            store[(cluster["cluster_id"], judge)] = {
                "cluster_id": cluster["cluster_id"],
                "judge": judge,
                "rubric_version": RUBRIC_VERSION,
                "scores": scores,
                "halluzination": halluzination,
                "begruendung": begruendung,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cached": cached,
            }
            print(
                f"{cluster['cluster_id']} [{judge}] -> {'cached' if cached else 'API'}"
            )

    entries = [store[key] for key in sorted(store)]
    out_path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{len(entries)} entries -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--judges", nargs="+", default=list(API_JUDGE_MODELS))
    parser.add_argument("--variant", default="v1", choices=sorted(VARIANT_PROMPTS))
    parser.add_argument("--cluster-ids", nargs="+", default=None)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    asyncio.run(
        run(
            args.limit,
            args.judges,
            args.variant,
            cluster_ids=args.cluster_ids,
            results_dir=args.results_dir,
        )
    )


if __name__ == "__main__":
    main()
