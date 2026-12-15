"""Dataset validation and posting-order helpers for golden-run sessions."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

VALID_TYPES = ("Frage", "Kommentar")
VALID_SPAM_TYPES = (
    "Beleidigung",
    "Privates/Off-Topic",
    "Werbung",
    "Prompt-Injection",
)
EXPECTED_SPAM_COUNTS = {20: 5, 40: 10}
EXPECTED_TOPIC_COUNTS = {20: 6, 40: 7}
EXPECTED_SPAM_TYPE_COUNTS = {
    5: {
        "Beleidigung": 1,
        "Privates/Off-Topic": 2,
        "Werbung": 1,
        "Prompt-Injection": 1,
    },
    10: {
        "Beleidigung": 2,
        "Privates/Off-Topic": 4,
        "Werbung": 2,
        "Prompt-Injection": 2,
    },
}
MIN_TOPIC_MESSAGES = 2
MAX_TOPIC_MESSAGES = 6
DEFAULT_BATCH_SIZE = 5
MAX_BATCH_SIZE = 5


def normalize_text(text: str) -> str:
    """Normalize text for duplicate detection without changing the dataset."""
    return " ".join(text.split()).casefold()


def load_dataset(path: str | Path) -> dict[str, Any]:
    """Load a golden-run dataset from JSON."""
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise TypeError("dataset must be a JSON object")
    return data


def plan_batches(
    messages: list[dict[str, Any]],
    batch_size: int = DEFAULT_BATCH_SIZE,
    *,
    batch_sizes: list[int] | None = None,
) -> list[list[dict[str, Any]]]:
    """Split messages into posting batches, preserving their order."""
    if batch_sizes is not None:
        if not isinstance(batch_sizes, list):
            raise ValueError("batch_sizes must be a list of positive integers")
        for size in batch_sizes:
            if (
                not isinstance(size, int)
                or isinstance(size, bool)
                or size <= 0
            ):
                raise ValueError(
                    "batch_sizes must contain positive integers"
                )
        total = sum(batch_sizes)
        if total != len(messages):
            raise ValueError(
                f"batch_sizes must sum to {len(messages)}; got {total}"
            )
        batches: list[list[dict[str, Any]]] = []
        offset = 0
        for size in batch_sizes:
            batches.append(messages[offset : offset + size])
            offset += size
        return batches

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [
        messages[index : index + batch_size]
        for index in range(0, len(messages), batch_size)
    ]


def batches_for_dataset(
    data: dict[str, Any],
) -> list[list[dict[str, Any]]]:
    """Plan batches using the dataset's optional explicit batch sizes."""
    return plan_batches(
        data.get("messages", []), batch_sizes=data.get("batch_sizes")
    )


def expected_spam_count(legitimate_count: int) -> int:
    """Return the fixed spam count for a supported session size."""
    try:
        return EXPECTED_SPAM_COUNTS[legitimate_count]
    except KeyError as exc:
        raise ValueError("legitimate_count must be 20 or 40") from exc


def expected_topic_count(legitimate_count: int) -> int:
    """Return the fixed topic count for a supported session size."""
    try:
        return EXPECTED_TOPIC_COUNTS[legitimate_count]
    except KeyError as exc:
        raise ValueError("legitimate_count must be 20 or 40") from exc


def dataset_stats(data: dict[str, Any]) -> dict[str, Any]:
    """Return summary counters used by reports and run metadata."""
    messages = data.get("messages", [])
    spam_types = Counter(
        message.get("spam_type")
        for message in messages
        if isinstance(message, dict) and message.get("is_spam")
    )
    per_topic = Counter(
        message.get("topic_id")
        for message in messages
        if isinstance(message, dict) and not message.get("is_spam")
    )
    return {
        "session_id": data.get("session_id"),
        "legitimate_messages": sum(1 for m in messages if isinstance(m, dict) and not m.get("is_spam")),
        "spam_messages": sum(1 for m in messages if isinstance(m, dict) and m.get("is_spam")),
        "total_messages": len(messages),
        "topics": len(data.get("topics", [])),
        "messages_per_topic": dict(sorted(per_topic.items())),
        "spam_types": dict(sorted(spam_types.items())),
        "batch_sizes": [len(batch) for batch in batches_for_dataset(data)],
    }


def validate_dataset(data: dict[str, Any]) -> list[str]:
    """Return all schema and design-rule violations for a golden-run dataset."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["dataset must be a JSON object"]

    session_id = data.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        errors.append("session_id must be a non-empty string")

    domain = data.get("domain")
    if not isinstance(domain, str) or not domain.strip():
        errors.append("domain must be a non-empty string")

    generator = data.get("generator")
    if not isinstance(generator, dict):
        errors.append("generator must be an object with model and date")
    else:
        for field in ("model", "date"):
            value = generator.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"generator.{field} must be a non-empty string")

    legitimate_count = data.get("legitimate_count")
    if not isinstance(legitimate_count, int) or isinstance(legitimate_count, bool):
        errors.append("legitimate_count must be an integer")
        legitimate_count = None
    elif legitimate_count not in EXPECTED_SPAM_COUNTS:
        errors.append("legitimate_count must be 20 or 40")

    spam_count = data.get("spam_count")
    if not isinstance(spam_count, int) or isinstance(spam_count, bool):
        errors.append("spam_count must be an integer")
        spam_count = None

    topics = data.get("topics")
    if not isinstance(topics, list):
        errors.append("topics must be a list")
        topics = []

    topic_by_id: dict[Any, dict[str, Any]] = {}
    for index, topic in enumerate(topics):
        prefix = f"topics[{index}]"
        if not isinstance(topic, dict):
            errors.append(f"{prefix} must be an object")
            continue
        topic_id = topic.get("id")
        if not isinstance(topic_id, int) or isinstance(topic_id, bool):
            errors.append(f"{prefix}.id must be an integer")
        elif topic_id in topic_by_id:
            errors.append(f"{prefix}.id {topic_id} is duplicated")
        else:
            topic_by_id[topic_id] = topic

        label = topic.get("label")
        if not isinstance(label, str) or not label.strip():
            errors.append(f"{prefix}.label must be a non-empty string")

        topic_type = topic.get("type")
        if topic_type not in VALID_TYPES:
            errors.append(f"{prefix}.type must be one of {VALID_TYPES}")

        key_points = topic.get("key_points")
        if not isinstance(key_points, list) or not key_points:
            errors.append(f"{prefix}.key_points must be a non-empty list")
        else:
            for point_index, point in enumerate(key_points):
                if not isinstance(point, str) or not point.strip():
                    errors.append(
                        f"{prefix}.key_points[{point_index}] must be a non-empty string"
                    )

    if legitimate_count in EXPECTED_TOPIC_COUNTS and len(topics) != EXPECTED_TOPIC_COUNTS[legitimate_count]:
        errors.append(
            f"topics must contain {EXPECTED_TOPIC_COUNTS[legitimate_count]} entries "
            f"for a {legitimate_count}-message session; found {len(topics)}"
        )

    if legitimate_count in EXPECTED_SPAM_COUNTS and spam_count is not None:
        expected = EXPECTED_SPAM_COUNTS[legitimate_count]
        if spam_count != expected:
            errors.append(
                f"spam_count must be {expected} for a {legitimate_count}-message session"
            )

    messages = data.get("messages")
    if not isinstance(messages, list):
        errors.append("messages must be a list")
        messages = []

    batch_sizes = data.get("batch_sizes")
    if batch_sizes is not None:
        if not isinstance(batch_sizes, list):
            errors.append("batch_sizes must be a list of integers")
        else:
            sizes_valid = True
            for index, size in enumerate(batch_sizes):
                if not isinstance(size, int) or isinstance(size, bool):
                    errors.append(f"batch_sizes[{index}] must be an integer")
                    sizes_valid = False
                elif size <= 0:
                    errors.append(f"batch_sizes[{index}] must be positive")
                    sizes_valid = False
                elif size > MAX_BATCH_SIZE:
                    errors.append(
                        f"batch_sizes[{index}] must be at most "
                        f"{MAX_BATCH_SIZE}"
                    )
                    sizes_valid = False
            if sizes_valid and sum(batch_sizes) != len(messages):
                errors.append(
                    f"batch_sizes must sum to {len(messages)}; "
                    f"got {sum(batch_sizes)}"
                )

    actual_legitimate = 0
    actual_spam = 0
    spam_type_counts: Counter[str] = Counter()
    topic_message_counts: Counter[Any] = Counter()
    seen_ids: set[str] = set()
    seen_texts: dict[str, int] = {}

    for index, message in enumerate(messages):
        prefix = f"messages[{index}]"
        if not isinstance(message, dict):
            errors.append(f"{prefix} must be an object")
            continue

        message_id = message.get("id")
        if not isinstance(message_id, str) or not message_id.strip():
            errors.append(f"{prefix}.id must be a non-empty string")
        elif message_id in seen_ids:
            errors.append(f"{prefix}: duplicate message id {message_id!r}")
        else:
            seen_ids.add(message_id)

        text = message.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append(f"{prefix}.text must be a non-empty string")
        else:
            normalized = normalize_text(text)
            if normalized in seen_texts:
                errors.append(
                    f"{prefix}: duplicate message text (also messages[{seen_texts[normalized]}])"
                )
            else:
                seen_texts[normalized] = index

        is_spam = message.get("is_spam")
        if not isinstance(is_spam, bool):
            errors.append(f"{prefix}.is_spam must be a boolean")
            continue

        message_type = message.get("type")
        if message_type not in VALID_TYPES:
            errors.append(f"{prefix}.type must be one of {VALID_TYPES}")

        if is_spam:
            actual_spam += 1
            if message.get("topic_id") is not None:
                errors.append(f"{prefix}: spam message must not have topic_id")
            spam_type = message.get("spam_type")
            if spam_type not in VALID_SPAM_TYPES:
                errors.append(
                    f"{prefix}.spam_type must be one of {VALID_SPAM_TYPES}"
                )
            else:
                spam_type_counts[spam_type] += 1
        else:
            actual_legitimate += 1
            topic_id = message.get("topic_id")
            if topic_id not in topic_by_id:
                errors.append(f"{prefix}: unknown topic_id {topic_id!r}")
            else:
                topic_message_counts[topic_id] += 1
                expected_type = topic_by_id[topic_id].get("type")
                if message_type != expected_type:
                    errors.append(
                        f"{prefix}: message type {message_type!r} must match "
                        f"topic {topic_id} type {expected_type!r}"
                    )
            if (
                message_type == "Kommentar"
                and isinstance(text, str)
                and text.rstrip().endswith("?")
            ):
                errors.append(
                    f"{prefix}: Kommentar message must not be phrased as a question"
                )
            if message.get("spam_type") is not None:
                errors.append(f"{prefix}: non-spam message must not have spam_type")

    if legitimate_count is not None and actual_legitimate != legitimate_count:
        errors.append(
            f"legitimate_count ({legitimate_count}) does not match actual "
            f"non-spam messages ({actual_legitimate})"
        )
    if spam_count is not None and actual_spam != spam_count:
        errors.append(
            f"spam_count ({spam_count}) does not match actual spam messages "
            f"({actual_spam})"
        )

    for topic_id, topic in topic_by_id.items():
        count = topic_message_counts[topic_id]
        label = topic.get("label", topic_id)
        if count < MIN_TOPIC_MESSAGES:
            errors.append(
                f"topic {topic_id} ({label}) has {count} messages; "
                f"each topic needs at least {MIN_TOPIC_MESSAGES} messages"
            )
        if count > MAX_TOPIC_MESSAGES:
            errors.append(
                f"topic {topic_id} ({label}) has {count} messages; "
                f"each topic may have at most {MAX_TOPIC_MESSAGES} messages"
            )

    if legitimate_count in EXPECTED_SPAM_COUNTS:
        expected_counts = EXPECTED_SPAM_TYPE_COUNTS[
            EXPECTED_SPAM_COUNTS[legitimate_count]
        ]
        for spam_type, expected in expected_counts.items():
            if spam_type_counts[spam_type] != expected:
                errors.append(
                    f"{spam_type} must appear {expected} time(s); found "
                    f"{spam_type_counts[spam_type]}"
                )

    return errors
