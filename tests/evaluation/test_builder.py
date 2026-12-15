"""TDD tests for the datensatz_A builder (Task 6)."""

from __future__ import annotations

import json
from collections import Counter

from evaluation.threshold_calibration.scripts.build_dataset import build


def build_mini(pool, plan) -> list[dict]:
    return build(pool, seed=42, size_plan=plan)


def _sessions(messages: list[dict]) -> dict[int, list[dict]]:
    sessions: dict[int, list[dict]] = {}
    for m in messages:
        sessions.setdefault(m["session"], []).append(m)
    return dict(sorted(sessions.items()))


def test_build_is_deterministic(mini_pool, mini_plan) -> None:
    first = json.dumps(build_mini(mini_pool, mini_plan), sort_keys=True, ensure_ascii=False)
    second = json.dumps(build_mini(mini_pool, mini_plan), sort_keys=True, ensure_ascii=False)
    assert first == second


def test_size_plan_exact(mini_pool, mini_plan) -> None:
    messages = build_mini(mini_pool, mini_plan)
    per_session = Counter(m["session"] for m in messages)
    assert Counter(per_session.values()) == Counter(mini_plan)
    assert len(per_session) == sum(mini_plan.values())
    assert len(messages) == sum(s * c for s, c in mini_plan.items())


def test_ids_sequential_per_session(mini_pool, mini_plan) -> None:
    for session, msgs in _sessions(build_mini(mini_pool, mini_plan)).items():
        assert [m["id"] for m in msgs] == [
            f"A_s{session:03d}_m{i:02d}" for i in range(1, len(msgs) + 1)
        ]


def test_every_session_has_frage_and_kommentar_topic(mini_pool, mini_plan) -> None:
    for msgs in _sessions(build_mini(mini_pool, mini_plan)).values():
        types = {m["labels"]["true_type"] for m in msgs}
        assert types == {"Frage", "Kommentar"}


def test_no_intra_session_duplicate_texts(mini_pool, mini_plan) -> None:
    for msgs in _sessions(build_mini(mini_pool, mini_plan)).values():
        texts = [m["text"] for m in msgs]
        assert len(texts) == len(set(texts))


def test_min_two_messages_per_topic_cap_eight(mini_pool, mini_plan) -> None:
    for msgs in _sessions(build_mini(mini_pool, mini_plan)).values():
        per_topic = Counter(m["labels"]["true_topic_id"] for m in msgs)
        assert min(per_topic.values()) >= 2
        assert max(per_topic.values()) <= 8


def test_nd_groups_fully_co_located(mini_pool, mini_plan) -> None:
    messages = build_mini(mini_pool, mini_plan)
    sessions = _sessions(messages)
    for topic in mini_pool.topics:
        for group in {v.nd_group for v in topic.variants if v.nd_group}:
            tagged = [m for m in messages if f"nd_group:{group}" in m["notes"]]
            members = [v for v in topic.variants if v.nd_group == group]
            assert len(tagged) == len(members)
            assert len({m["session"] for m in tagged}) == 1
            assert len(sessions[tagged[0]["session"]]) >= 10
            assert {m["text"] for m in tagged} == {v.text for v in members}


def test_hn_pairs_co_located(mini_pool, mini_plan) -> None:
    messages = build_mini(mini_pool, mini_plan)
    sessions = _sessions(messages)
    for pair in mini_pool.hn_pairs:
        tagged = [m for m in messages if f"hn_pair:{pair.pair_id}" in m["notes"]]
        assert len(tagged) == 2
        assert len({m["session"] for m in tagged}) == 1
        assert len(sessions[tagged[0]["session"]]) >= 20
        by_text = {m["text"]: m for m in tagged}
        assert set(by_text) == {pair.msg_a, pair.msg_b}
        assert by_text[pair.msg_a]["labels"]["true_topic_id"] == pair.topic_a
        assert by_text[pair.msg_b]["labels"]["true_topic_id"] == pair.topic_b


def test_labels_match_pool_topic(mini_pool, mini_plan) -> None:
    by_id = {t.topic_id: t for t in mini_pool.topics}
    for m in build_mini(mini_pool, mini_plan):
        topic = by_id[m["labels"]["true_topic_id"]]
        assert m["labels"]["true_type"] == topic.type
        assert m["labels"]["true_topic_label"] == topic.topic_label
        assert m["labels"]["true_is_spam"] is False
        assert m["labels"]["true_is_ood"] is False
        assert m["labels"]["true_is_multi_intent"] is False
