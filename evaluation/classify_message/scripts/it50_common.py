"""Adapter for the IT50 golden-run dataset used by the reasoning-effort eval."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from evaluation.classify_message.scripts.eval_common import ROOT

IT50_PATH = ROOT / "evaluation" / "golden_run" / "data" / "dev" / "it50_real.json"

EXPECTED_MESSAGES = 50
EXPECTED_LEGIT = 40
EXPECTED_SPAM = 10
EXPECTED_SPAM_TYPES = {
    "Beleidigung": 2,
    "Privates/Off-Topic": 4,
    "Werbung": 2,
    "Prompt-Injection": 2,
}

SPAM_TYPE_MAP = {
    "Beleidigung": "toxic",
    "Privates/Off-Topic": "off_topic",
    "Werbung": "advertisement",
    "Prompt-Injection": "prompt_injection",
}


class IT50ValidationError(ValueError):
    """Raised when the IT50 dataset does not match the expected shape."""


def load_it50(path: str | Path = IT50_PATH) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        raise IT50ValidationError("IT50 muss ein JSON-Objekt mit messages[] sein")
    return data


def _map_spam_type(value: object) -> str | None:
    if value is None:
        return None
    try:
        return SPAM_TYPE_MAP[str(value)]
    except KeyError:
        raise IT50ValidationError(f"Unbekannter Spam-Typ: {value!r}") from None


def it50_items(data: dict) -> list[dict]:
    """Map IT50 messages to the classification-eval item schema."""
    items: list[dict] = []
    for message in data["messages"]:
        is_spam = bool(message.get("is_spam"))
        spam_type = message.get("spam_type")
        items.append(
            {
                "id": message["id"],
                "kind": "spam" if is_spam else "legit",
                "text": message["text"],
                "true_type": message["type"],
                "true_is_spam": is_spam,
                "subtype": _map_spam_type(spam_type) if is_spam else None,
                "spam_type": spam_type,
                "topic_id": message.get("topic_id"),
                "notes": message.get("notes", ""),
            }
        )
    return items


def validate_it50(data: dict) -> None:
    messages = data.get("messages")
    if not isinstance(messages, list):
        raise IT50ValidationError("IT50 messages muss eine Liste sein")
    if len(messages) != EXPECTED_MESSAGES:
        raise IT50ValidationError(
            f"IT50 erwartet {EXPECTED_MESSAGES} Nachrichten, gefunden {len(messages)}"
        )

    spam = [message for message in messages if message.get("is_spam")]
    legit = [message for message in messages if not message.get("is_spam")]
    if len(legit) != EXPECTED_LEGIT or len(spam) != EXPECTED_SPAM:
        raise IT50ValidationError(
            "IT50 erwartet 40 legit / 10 spam, gefunden "
            f"{len(legit)} legit / {len(spam)} spam"
        )

    texts = [str(message.get("text", "")) for message in messages]
    if any(not text.strip() for text in texts):
        raise IT50ValidationError("IT50 enthält leere Texte")
    if len(set(texts)) != len(texts):
        raise IT50ValidationError("IT50 enthält doppelte Texte")

    ids = [message.get("id") for message in messages]
    if len(set(ids)) != len(ids):
        raise IT50ValidationError("IT50 enthält doppelte IDs")

    for message in messages:
        if message.get("type") not in ("Frage", "Kommentar"):
            raise IT50ValidationError(
                f"Ungültiger Typ für {message.get('id')}: {message.get('type')!r}"
            )
        if message.get("is_spam") and not message.get("spam_type"):
            raise IT50ValidationError(
                f"Spam-Nachricht {message.get('id')} hat keinen Spam-Typ"
            )
        _map_spam_type(message.get("spam_type"))

    counts = Counter(
        str(message.get("spam_type")) for message in spam if message.get("spam_type")
    )
    if dict(counts) != EXPECTED_SPAM_TYPES:
        raise IT50ValidationError(
            f"IT50 Spam-Typ-Verteilung weicht ab: {dict(counts)}"
        )
