"""Shared offline helpers for the classification evaluation.

Pure helpers only: prompt fingerprint, cache, metrics. The LLM call itself
stays in the production client (backend.services.llm_gateway.LLMClient).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from backend.services.llm_gateway import CLASSIFY_FEW_SHOTS, CLASSIFY_SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "evaluation" / "classify_message" / "data"
POOL_DIR = DATA_DIR / "pool"
RESULTS_DIR = ROOT / "evaluation" / "classify_message" / "results"
CACHE_PATH = RESULTS_DIR / "cache" / "classify.jsonl"
DATENSATZ_A_PATH = (
    ROOT
    / "evaluation"
    / "threshold_calibration"
    / "embeddings_small"
    / "data"
    / "datensatz_A.json"
)

TYPE_LABELS = ("Frage", "Kommentar")
SPAM_SUBTYPES = (
    "advertisement",
    "toxic",
    "threat",
    "prompt_injection",
    "gibberish",
    "off_topic",
)
STYLES = ("slang", "formal", "mixed")
LENGTHS = ("kurz", "mittel", "lang")
DIFFICULTIES = ("leicht", "mittel", "getarnt")


def prompt_fingerprint(
    system_prompt: str = CLASSIFY_SYSTEM_PROMPT,
    few_shots: tuple[tuple[str, str], ...] = CLASSIFY_FEW_SHOTS,
) -> str:
    """Stable fingerprint of the frozen classification prompt."""
    blob = json.dumps(
        {"system": system_prompt, "few_shots": [list(pair) for pair in few_shots]},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def cache_key(text: str, model: str, fingerprint: str) -> str:
    """Stable cache key over model + prompt fingerprint + text."""
    blob = json.dumps(
        {"model": model, "fingerprint": fingerprint, "text": text},
        ensure_ascii=False,
        sort_keys=True,
    )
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


def confusion(
    pairs: list[tuple[str, str]], labels: tuple[str, ...] = TYPE_LABELS
) -> dict[str, dict[str, int]]:
    matrix = {true: {pred: 0 for pred in labels} for true in labels}
    for true, pred in pairs:
        matrix[true][pred] += 1
    return matrix


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def mcc(tp: int, tn: int, fp: int, fn: int) -> float:
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denominator if denominator else 0.0


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval (95 % by default); (0, 0) for n == 0."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return (max(0.0, center - half), min(1.0, center + half))


def type_metrics(pairs: list[tuple[str, str]]) -> dict:
    """Type metrics over unique texts, one row per text."""
    n = len(pairs)
    matrix = confusion(pairs)
    correct = sum(matrix[label][label] for label in TYPE_LABELS)
    per_class: dict[str, dict] = {}
    for label in TYPE_LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in TYPE_LABELS if other != label)
        fn = sum(matrix[label][other] for other in TYPE_LABELS if other != label)
        per_class[label] = {**prf(tp, fp, fn), "support": sum(matrix[label].values())}
    recalls = [per_class[label]["recall"] for label in TYPE_LABELS]
    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "balanced_accuracy": sum(recalls) / len(recalls),
        "ci_accuracy": wilson_ci(correct, n),
        "confusion": matrix,
        "per_class": per_class,
    }


def weighted_accuracy(pairs: list[tuple[str, str]], weights: list[int]) -> dict:
    """Session-weighted view: each unique text counts as often as it occurs."""
    n = sum(weights)
    correct = sum(w for (true, pred), w in zip(pairs, weights, strict=True) if true == pred)
    recalls = []
    for label in TYPE_LABELS:
        support = sum(
            w for (true, _), w in zip(pairs, weights, strict=True) if true == label
        )
        hit = sum(
            w
            for (true, pred), w in zip(pairs, weights, strict=True)
            if true == label and pred == label
        )
        recalls.append(hit / support if support else 0.0)
    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "balanced_accuracy": sum(recalls) / len(recalls),
    }


def spam_metrics(rows: list[tuple[bool, bool, str | None]]) -> dict:
    """Spam metrics over (true_is_spam, pred_is_spam, subtype) rows."""
    tp = sum(1 for true, pred, _ in rows if true and pred)
    fn = sum(1 for true, pred, _ in rows if true and not pred)
    fp = sum(1 for true, pred, _ in rows if not true and pred)
    tn = sum(1 for true, pred, _ in rows if not true and not pred)
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    per_subtype: dict[str, dict] = {}
    for subtype in sorted({subtype for true, _, subtype in rows if true and subtype}):
        positives = [(true, pred) for true, pred, st in rows if true and st == subtype]
        hits = sum(1 for _, pred in positives if pred)
        per_subtype[subtype] = {"n": len(positives), "recall": hits / len(positives)}
    return {
        "n": tp + fn + fp + tn,
        "accuracy": (tp + tn) / (tp + fn + fp + tn) if (tp + fn + fp + tn) else 0.0,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        **prf(tp, fp, fn),
        "balanced_accuracy": (recall + specificity) / 2,
        "mcc": mcc(tp, tn, fp, fn),
        "recall_ci": wilson_ci(tp, tp + fn),
        "per_subtype": per_subtype,
    }
