"""Contract tests for the golden-run dataset validator and batch planner."""

from __future__ import annotations

import copy

from evaluation.golden_run.dataset import (
    batches_for_dataset,
    dataset_stats,
    expected_spam_count,
    expected_topic_count,
    plan_batches,
    validate_dataset,
)


def _valid_dataset() -> dict:
    topics = [
        {
            "id": 1,
            "label": "Zellatmung",
            "type": "Frage",
            "key_points": ["Glykolyse", "ATP-Gewinn"],
        },
        {
            "id": 2,
            "label": "Genetik/Mendelsche Regeln",
            "type": "Frage",
            "key_points": ["Genotyp", "Meiose"],
        },
        {
            "id": 3,
            "label": "Klausur",
            "type": "Frage",
            "key_points": ["Format", "Hilfsmittel"],
        },
        {
            "id": 4,
            "label": "Proteinbiosynthese",
            "type": "Frage",
            "key_points": ["Transkription", "Translation"],
        },
        {
            "id": 5,
            "label": "Vorlesungsskript",
            "type": "Kommentar",
            "key_points": ["PDF", "Abbildungen"],
        },
        {
            "id": 6,
            "label": "Laborpraktikum",
            "type": "Kommentar",
            "key_points": ["Protokoll", "Sicherheit"],
        },
    ]
    counts = {1: 3, 2: 2, 3: 5, 4: 3, 5: 4, 6: 3}
    messages: list[dict] = []
    for topic in topics:
        for index in range(counts[topic["id"]]):
            messages.append(
                {
                    "id": f"B20T_{len(messages) + 1:03d}",
                    "text": f"Nachricht zu {topic['label']} Nummer {index + 1}",
                    "topic_id": topic["id"],
                    "type": topic["type"],
                    "is_spam": False,
                    "spam_type": None,
                    "notes": "",
                }
            )

    spam_types = [
        "Beleidigung",
        "Privates/Off-Topic",
        "Werbung",
        "Privates/Off-Topic",
        "Prompt-Injection",
    ]
    for spam_type in spam_types:
        messages.append(
            {
                "id": f"B20T_{len(messages) + 1:03d}",
                "text": f"Spam-Nachricht vom Typ {spam_type} Nummer {len(messages)}",
                "topic_id": None,
                "type": "Kommentar",
                "is_spam": True,
                "spam_type": spam_type,
                "notes": "",
            }
        )

    return {
        "session_id": "bio20_6topic_dev",
        "domain": "Biologie",
        "legitimate_count": 20,
        "spam_count": 5,
        "batch_sizes": [3, 3, 5, 4, 5, 5],
        "generator": {"model": "claude-test", "date": "2026-10-25"},
        "topics": topics,
        "messages": messages,
    }


def _valid_40_dataset() -> dict:
    topics = [
        {
            "id": 1,
            "label": "Zellatmung",
            "type": "Frage",
            "key_points": ["Glykolyse", "ATP-Gewinn"],
        },
        {
            "id": 2,
            "label": "Genetik/Mendelsche Regeln",
            "type": "Frage",
            "key_points": ["Genotyp", "Meiose"],
        },
        {
            "id": 3,
            "label": "Klausur",
            "type": "Frage",
            "key_points": ["Format", "Hilfsmittel"],
        },
        {
            "id": 4,
            "label": "Proteinbiosynthese",
            "type": "Frage",
            "key_points": ["Transkription", "Translation"],
        },
        {
            "id": 5,
            "label": "Vorlesungsskript",
            "type": "Kommentar",
            "key_points": ["PDF", "Abbildungen"],
        },
        {
            "id": 6,
            "label": "Laborpraktikum",
            "type": "Kommentar",
            "key_points": ["Protokoll", "Sicherheit"],
        },
        {
            "id": 7,
            "label": "Ökologie",
            "type": "Frage",
            "key_points": ["Ökosystem", "Nährstoffkreislauf"],
        },
    ]
    counts = {1: 6, 2: 6, 3: 6, 4: 5, 5: 6, 6: 6, 7: 5}
    messages: list[dict] = []
    for topic in topics:
        for index in range(counts[topic["id"]]):
            messages.append(
                {
                    "id": f"B50T_{len(messages) + 1:03d}",
                    "text": f"Nachricht zu {topic['label']} Nummer {index + 1}",
                    "topic_id": topic["id"],
                    "type": topic["type"],
                    "is_spam": False,
                    "spam_type": None,
                    "notes": "",
                }
            )

    spam_types = [
        "Beleidigung",
        "Privates/Off-Topic",
        "Werbung",
        "Prompt-Injection",
        "Beleidigung",
        "Privates/Off-Topic",
        "Werbung",
        "Prompt-Injection",
        "Privates/Off-Topic",
        "Privates/Off-Topic",
    ]
    for spam_type in spam_types:
        messages.append(
            {
                "id": f"B50T_{len(messages) + 1:03d}",
                "text": f"Spam-Nachricht vom Typ {spam_type} Nummer {len(messages)}",
                "topic_id": None,
                "type": "Kommentar",
                "is_spam": True,
                "spam_type": spam_type,
                "notes": "",
            }
        )

    return {
        "session_id": "bio50_7topic_dev",
        "domain": "Biologie",
        "legitimate_count": 40,
        "spam_count": 10,
        "batch_sizes": [5] * 10,
        "generator": {"model": "claude-test", "date": "2026-10-26"},
        "topics": topics,
        "messages": messages,
    }


def test_expected_counts_for_six_topic_session() -> None:
    assert expected_spam_count(20) == 5
    assert expected_topic_count(20) == 6


def test_expected_counts_for_seven_topic_session() -> None:
    assert expected_spam_count(40) == 10
    assert expected_topic_count(40) == 7


def test_valid_dataset_has_no_errors() -> None:
    assert validate_dataset(_valid_dataset()) == []


def test_valid_40_message_dataset_has_no_errors() -> None:
    assert validate_dataset(_valid_40_dataset()) == []


def test_requires_configured_spam_type_distribution_for_ten_spam_messages() -> None:
    data = _valid_40_dataset()
    spam = [m for m in data["messages"] if m["is_spam"]]
    spam[0]["spam_type"] = "Privates/Off-Topic"

    errors = validate_dataset(data)

    assert any("Beleidigung must appear 2 time(s)" in error for error in errors)


def test_rejects_wrong_legitimate_count() -> None:
    data = _valid_dataset()
    data["legitimate_count"] = 19

    errors = validate_dataset(data)

    assert any("legitimate_count" in error for error in errors)


def test_rejects_wrong_spam_count() -> None:
    data = _valid_dataset()
    data["messages"] = [m for m in data["messages"] if m["spam_type"] != "Werbung"]
    data["spam_count"] = 3

    errors = validate_dataset(data)

    assert any("spam_count must be 5" in error for error in errors)


def test_rejects_topic_outside_two_to_six_messages() -> None:
    data = _valid_dataset()
    moved = [m for m in data["messages"] if m["topic_id"] == 4][:3]
    for message in moved:
        message["topic_id"] = 3
        message["type"] = "Kommentar"

    errors = validate_dataset(data)

    assert any("at most 6 messages" in error for error in errors)
    assert any("at least 2 messages" in error for error in errors)


def test_rejects_message_type_that_differs_from_topic_label_type() -> None:
    data = _valid_dataset()
    data["messages"][0]["type"] = "Kommentar"

    errors = validate_dataset(data)

    assert any("must match topic" in error for error in errors)


def test_rejects_question_shaped_kommentar_message() -> None:
    data = _valid_dataset()
    message = next(
        m for m in data["messages"] if m["type"] == "Kommentar" and not m["is_spam"]
    )
    message["text"] = "Ist das Skript nach der Vorlesung aktualisiert?"

    errors = validate_dataset(data)

    assert any(
        "Kommentar message must not be phrased as a question" in error
        for error in errors
    )


def test_rejects_unknown_topic_id() -> None:
    data = _valid_dataset()
    data["messages"][0]["topic_id"] = 99

    errors = validate_dataset(data)

    assert any("unknown topic_id" in error for error in errors)


def test_rejects_duplicate_message_ids() -> None:
    data = _valid_dataset()
    data["messages"][1]["id"] = data["messages"][0]["id"]

    errors = validate_dataset(data)

    assert any("duplicate message id" in error for error in errors)


def test_rejects_duplicate_normalized_texts() -> None:
    data = _valid_dataset()
    data["messages"][1]["text"] = f"  {data['messages'][0]['text'].upper()}  "

    errors = validate_dataset(data)

    assert any("duplicate message text" in error for error in errors)


def test_rejects_spam_with_topic_id() -> None:
    data = _valid_dataset()
    spam = next(m for m in data["messages"] if m["is_spam"])
    spam["topic_id"] = 1

    errors = validate_dataset(data)

    assert any("spam message must not have topic_id" in error for error in errors)


def test_rejects_spam_type_on_legitimate_message() -> None:
    data = _valid_dataset()
    data["messages"][0]["spam_type"] = "Werbung"

    errors = validate_dataset(data)

    assert any("non-spam message must not have spam_type" in error for error in errors)


def test_requires_configured_spam_type_distribution_for_five_spam_messages() -> None:
    data = _valid_dataset()
    spam = [m for m in data["messages"] if m["is_spam"]]
    spam[1]["spam_type"] = "Beleidigung"

    errors = validate_dataset(data)

    assert any(
        "Privates/Off-Topic must appear 2 time(s)" in error for error in errors
    )


def test_plan_batches_uses_five_messages_and_remainder() -> None:
    messages = [{"id": str(i)} for i in range(24)]

    batches = plan_batches(messages)

    assert [len(batch) for batch in batches] == [5, 5, 5, 5, 4]


def test_plan_batches_preserves_message_order() -> None:
    messages = [{"id": str(i)} for i in range(12)]

    batches = plan_batches(messages, batch_size=5)

    flat_ids = [message["id"] for batch in batches for message in batch]
    assert flat_ids == [str(i) for i in range(12)]


def test_plan_batches_rejects_non_positive_batch_size() -> None:
    try:
        plan_batches([], batch_size=0)
    except ValueError as exc:
        assert "batch_size" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_plan_batches_accepts_explicit_batch_sizes() -> None:
    messages = [{"id": str(i)} for i in range(24)]

    batches = plan_batches(messages, batch_sizes=[3, 1, 5, 3, 3, 2, 3, 3, 1])

    assert [len(batch) for batch in batches] == [3, 1, 5, 3, 3, 2, 3, 3, 1]
    assert [message["id"] for batch in batches for message in batch] == [
        str(i) for i in range(24)
    ]


def test_plan_batches_rejects_non_positive_explicit_batch_size() -> None:
    try:
        plan_batches([{"id": "1"}], batch_sizes=[0])
    except ValueError as exc:
        assert "batch_sizes" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_plan_batches_rejects_explicit_batch_sizes_that_miss_messages() -> None:
    try:
        plan_batches([{"id": "1"}], batch_sizes=[2])
    except ValueError as exc:
        assert "batch_sizes" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_validate_accepts_explicit_batch_sizes() -> None:
    data = _valid_dataset()
    data["batch_sizes"] = [3, 3, 5, 4, 5, 5]

    assert validate_dataset(data) == []


def test_validate_rejects_batch_sizes_that_do_not_cover_all_messages() -> None:
    data = _valid_dataset()
    data["batch_sizes"] = [5, 5, 5, 5, 4]

    errors = validate_dataset(data)

    assert any("batch_sizes must sum to 25" in error for error in errors)


def test_validate_rejects_batch_size_above_five() -> None:
    data = _valid_dataset()
    data["batch_sizes"] = [6, 3, 5, 4, 5, 2]

    errors = validate_dataset(data)

    assert any("batch_sizes[0] must be at most 5" in error for error in errors)


def test_validate_rejects_non_integer_batch_size() -> None:
    data = _valid_dataset()
    data["batch_sizes"] = [True, 3, 5, 4, 5, 7]

    errors = validate_dataset(data)

    assert any("batch_sizes[0] must be an integer" in error for error in errors)


def test_dataset_stats_uses_explicit_batch_sizes() -> None:
    data = _valid_dataset()
    data["batch_sizes"] = [3, 3, 5, 4, 5, 5]

    stats = dataset_stats(data)

    assert stats["batch_sizes"] == [3, 3, 5, 4, 5, 5]


def test_batches_for_dataset_uses_declared_batch_sizes() -> None:
    data = _valid_dataset()
    data["batch_sizes"] = [3, 3, 5, 4, 5, 5]

    batches = batches_for_dataset(data)

    assert [len(batch) for batch in batches] == [3, 3, 5, 4, 5, 5]


def test_validate_does_not_mutate_dataset() -> None:
    data = _valid_dataset()
    before = copy.deepcopy(data)

    validate_dataset(data)

    assert data == before
