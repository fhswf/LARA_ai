"""Shared helpers for the Luna cluster-summary evaluation."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from scipy.stats import spearmanr

EVAL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = EVAL_ROOT / "data"
RESULTS_DIR = EVAL_ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"

SEED = 42
SHORT_OK_MAX_WORDS = 25
HARD_MAX_WORDS = 30

PROMPT_V1 = (
    "Du fasst gruppierte studentische Rückmeldungen einer Vorlesung zusammen. "
    "Erstelle EINE prägnante deutsche Zusammenfassung (maximal 1-2 Sätze), die das "
    "gemeinsame Thema der Gruppe widerspiegelt. Nenne keine Namen und erfinde nichts."
)
PROMPT_V2 = (
    "Du bist ein präziser Assistent für Dozenten und "
    "fasst gruppierte studentische Rückmeldungen einer Vorlesung zusammen. "
    "Nenne alle eigenständigen wesentlichen Anliegen, gruppiert unter einem kurzen "
    "Oberbegriff, in maximal 30 Wörtern – so knapp wie möglich; Stichpunkte sind "
    "erlaubt. Fasse inhaltlich gleiche Anliegen zusammen. Die 30-Wörter-Grenze ist "
    "hart und schließt den Oberbegriff ein. Bleibe eng an den Nachrichten: keine "
    "Namen, keine Umkehrungen, keine Übertragung von Eigenschaften, keine Ergänzungen."
)
PROMPT_V3 = (
    "Du bist ein präziser Assistent für Dozenten und "
    "fasst gruppierte studentische Rückmeldungen einer Vorlesung zusammen. "
    "Nenne alle eigenständigen wesentlichen Anliegen, gruppiert unter einem kurzen "
    "Oberbegriff, in maximal 30 Wörtern – so knapp wie möglich; Stichpunkte sind "
    "erlaubt. Setze jeden Oberbegriff konsequent in Markdown-Fettschrift: "
    "**Oberbegriff:**. Verwende Fettschrift nur für Oberbegriffe. "
    "Fasse inhaltlich gleiche Anliegen zusammen. Die 30-Wörter-Grenze ist hart und "
    "schließt den Oberbegriff ein. Bleibe eng an den Nachrichten: keine Namen, keine "
    "Umkehrungen, keine Übertragung von Eigenschaften, keine Ergänzungen."
)
# V3 is the current production prompt but is intentionally not part of
# VARIANT_PROMPTS until a dedicated V3 evaluation is run.
VARIANT_PROMPTS = {
    "v1": PROMPT_V1,
    "v2": PROMPT_V2,
}
VARIANT_DISPLAY_NAMES = {
    "v1": "V1",
    "v2": "V2",
}
VARIANT_REPORT_SLUGS = {
    "v1": "V1",
    "v2": "V2",
}

SUMMARIZER_MODEL = "openai/gpt-6-luna"
SUMMARIZER_REASONING_EFFORT = "none"

# Judge 1 runs through the LiteLLM API; judges 2/3 are manual web-UI runs.
API_JUDGE_MODELS = ("openai/gpt-4o",)
MANUAL_JUDGE_MODEL = "google/gemini-3.8-flash"
DEEPSEEK_JUDGE_MODEL = "deepseek/deepseek-v4.1-flash"
MANUAL_JUDGE_MODELS = (MANUAL_JUDGE_MODEL, DEEPSEEK_JUDGE_MODEL)
JUDGE_MODELS = (*API_JUDGE_MODELS, *MANUAL_JUDGE_MODELS)

DIMENSIONS = (
    "thema_treue",
    "abdeckung",
    "praegnanz",
    "erfindungsfreiheit",
    "sprache",
)


def manual_judge_slug(model: str) -> str:
    """Short file-name slug for a manual judge, e.g. ``deepseek``."""
    return model.split("/")[-1].split("-")[0]


def user_payload(texts: list[str]) -> str:
    """Render cluster messages exactly like the production summarizer."""
    return "\n".join(f"- {text}" for text in texts)


def filter_clusters(
    clusters: list[dict], cluster_ids: list[str] | None
) -> list[dict]:
    """Return the requested clusters sorted by id, rejecting unknown ids."""
    if not cluster_ids:
        return clusters
    requested = set(cluster_ids)
    known = {cluster["cluster_id"]: cluster for cluster in clusters}
    unknown = sorted(requested - set(known))
    if unknown:
        raise ValueError(f"unknown cluster ids: {unknown}")
    return [known[cluster_id] for cluster_id in sorted(requested)]


def cache_key(model: str, payload: dict) -> str:
    """Stable cache key over model + JSON payload (key order insensitive)."""
    blob = json.dumps({"model": model, **payload}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


class JsonlCache:
    """Append-only JSONL cache keyed by hash; later lines win on reload."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._entries: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._entries[entry["key"]] = entry

    def get(self, key: str) -> dict | None:
        return self._entries.get(key)

    def put(self, key: str, value: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"key": key, **value}
        self._entries[key] = entry
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


_SENTENCE_RE = re.compile(r"[.!?]+")


def count_sentences(text: str) -> int:
    """Heuristic sentence count over runs of ``.!?``."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, len(_SENTENCE_RE.findall(stripped)))


def count_words(text: str) -> int:
    return len(text.split())


def length_metrics(
    text: str,
    max_words: int = SHORT_OK_MAX_WORDS,
    hard_max_words: int = HARD_MAX_WORDS,
) -> dict:
    """Deterministic length metrics with 25- and 30-word thresholds."""
    sentences = count_sentences(text)
    words = count_words(text)
    return {
        "chars": len(text),
        "words": words,
        "sentences": sentences,
        "one_sentence": sentences == 1,
        "short_ok": words <= max_words,
        "short_ok_25": words <= max_words,
        "short_ok_30": words <= hard_max_words,
    }


def _check_pairs(a: list, b: list) -> None:
    if not a or len(a) != len(b):
        raise ValueError(
            f"score lists must be non-empty and equal length: {len(a)} vs {len(b)}"
        )


def exact_agreement(a: list[int], b: list[int]) -> float:
    _check_pairs(a, b)
    return sum(x == y for x, y in zip(a, b)) / len(a)


def within_one_agreement(a: list[int], b: list[int]) -> float:
    _check_pairs(a, b)
    return sum(abs(x - y) <= 1 for x, y in zip(a, b)) / len(a)


def mean_abs_diff(a: list[int], b: list[int]) -> float:
    _check_pairs(a, b)
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def spearman(a: list[int], b: list[int]) -> float:
    _check_pairs(a, b)
    if len(set(a)) == 1 or len(set(b)) == 1:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def extract_json_object(text: str) -> dict:
    """Extract the first ``{...}`` JSON object from chatty model output."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"no JSON object in output: {text[:120]!r}")
    return json.loads(text[start : end + 1])
