#!/usr/bin/env python3
"""Harter Validator für ``datensatz_A`` (Threshold-Kalibrierung).

Prüft Schema, IDs, Typreinheit, Größenplan, Duplikate, Bundle-Co-Location,
Style-Lint, Frage-Anteil und Themen-Abdeckung. Exit 0 = ok, 1 = Fehler.

Usage:
    uv run python -m evaluation.threshold_calibration.scripts.validate_dataset
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from evaluation.threshold_calibration.scripts.build_dataset import (
    MAX_PER_TOPIC,
    MIN_PER_TOPIC,
    OUT_PATH,
    SIZE_PLAN,
    HNPair,
    Pool,
    Topic,
    Variant,
    load_pool,
)
from evaluation.threshold_calibration.scripts.check_topic_file import (
    EMOJI_RE,
    MATH_CHARS,
    MAX_TEXT_LEN,
    MIN_TEXT_LEN,
    _norm,
)

ID_RE = re.compile(r"^A_s(\d{3})_m(\d{2})$")
NOTE_RE = re.compile(r"^(nd_group|hn_pair):(.+)$")
FRAGE_SHARE_RANGE = (0.55, 0.65)
REUSE_WARNING_THRESHOLD = 4


def _index_pool(pool: Pool) -> tuple[dict, dict, dict[str, set[str]]]:
    variant_by_text: dict[str, tuple[Topic, Variant]] = {}
    hn_by_text: dict[str, tuple[HNPair, int]] = {}
    nd_groups: dict[str, set[str]] = {}
    for topic in pool.topics:
        for variant in topic.variants:
            variant_by_text[_norm(variant.text)] = (topic, variant)
            if variant.nd_group:
                nd_groups.setdefault(variant.nd_group, set()).add(_norm(variant.text))
    for pair in pool.hn_pairs:
        hn_by_text[_norm(pair.msg_a)] = (pair, pair.topic_a)
        hn_by_text[_norm(pair.msg_b)] = (pair, pair.topic_b)
    return variant_by_text, hn_by_text, nd_groups


def _check_text_lint(where: str, text: str, errors: list[str]) -> None:
    if text != text.strip():
        errors.append(f"{where}: führende/abschließende Leerzeichen")
    if "\n" in text or "\t" in text:
        errors.append(f"{where}: Zeilenumbruch/Tab im Text")
    if "  " in text:
        errors.append(f"{where}: Doppel-Leerzeichen")
    if not (MIN_TEXT_LEN <= len(text) <= MAX_TEXT_LEN):
        errors.append(f"{where}: Länge {len(text)} außerhalb {MIN_TEXT_LEN}..{MAX_TEXT_LEN}")
    if EMOJI_RE.search(text):
        errors.append(f"{where}: Emoji/Symbol gefunden")
    bad = sorted(set(text) & MATH_CHARS)
    if bad:
        errors.append(f"{where}: Unicode-Mathezeichen {bad}")


def validate(
    messages: list[dict],
    pool: Pool,
    size_plan: dict[int, int] | None = None,
) -> dict:
    plan = dict(size_plan or SIZE_PLAN)
    errors: list[str] = []
    warnings: list[str] = []

    topics_by_id = {t.topic_id: t for t in pool.topics}
    variant_by_text, hn_by_text, pool_nd_groups = _index_pool(pool)

    sessions: dict[int, list[dict]] = {}
    nd_msgs: dict[str, list[tuple[int, str]]] = {}
    hn_msgs: dict[str, list[tuple[int, str]]] = {}
    reuse: Counter = Counter()
    style_counts: Counter = Counter()
    length_counts: Counter = Counter()
    type_counts: Counter = Counter()
    topic_sessions: dict[int, set[int]] = {}

    for pos, msg in enumerate(messages, start=1):
        where = f"messages[{pos}]"
        if not isinstance(msg, dict):
            errors.append(f"{where}: kein Objekt")
            continue
        mid = msg.get("id")
        session = msg.get("session")
        text = msg.get("text")
        labels = msg.get("labels")
        notes = msg.get("notes", "")

        if not isinstance(mid, str) or not ID_RE.match(mid):
            errors.append(f"{where}: id {mid!r} verletzt Muster A_s<NNN>_m<NN>")
        if not isinstance(session, int):
            errors.append(f"{where}: session fehlt/kein int")
            continue
        if not isinstance(text, str):
            errors.append(f"{where}: text fehlt")
            continue
        _check_text_lint(where, text, errors)

        if not isinstance(labels, dict):
            errors.append(f"{where}: labels fehlen")
            continue
        true_type = labels.get("true_type")
        true_topic_id = labels.get("true_topic_id")
        true_label = labels.get("true_topic_label")
        for key in ("true_is_spam", "true_is_ood", "true_is_multi_intent"):
            if labels.get(key) is not False:
                errors.append(f"{where}: labels[{key}] muss False sein")
        if true_type not in ("Frage", "Kommentar"):
            errors.append(f"{where}: true_type {true_type!r} ungültig")
        if true_topic_id not in topics_by_id:
            errors.append(f"{where}: true_topic_id {true_topic_id!r} nicht im Pool")
            continue
        topic = topics_by_id[true_topic_id]
        if true_type != topic.type:
            errors.append(
                f"{where}: true_type {true_type!r} != Themen-Typ {topic.type!r}"
            )
        if true_label != topic.topic_label:
            errors.append(f"{where}: true_topic_label {true_label!r} != {topic.topic_label!r}")

        key = _norm(text)
        reuse[key] += 1
        if key in variant_by_text:
            owner, variant = variant_by_text[key]
            if owner.topic_id != true_topic_id:
                errors.append(
                    f"{where}: Text gehört zu Thema {owner.topic_id}, nicht {true_topic_id}"
                )
            style_counts[variant.style] += 1
            length_counts[variant.length] += 1
        elif key in hn_by_text:
            pair, expected_topic = hn_by_text[key]
            if expected_topic != true_topic_id:
                errors.append(
                    f"{where}: HN-Text {pair.pair_id} gehört zu Thema {expected_topic}"
                )
        else:
            errors.append(f"{where}: unbekannter Text (nicht im Pool): {text[:40]!r}")

        if not isinstance(notes, str):
            errors.append(f"{where}: notes kein String")
            notes = ""
        for token in notes.split():
            match = NOTE_RE.match(token)
            if not match:
                errors.append(f"{where}: unbekanntes notes-Token {token!r}")
                continue
            kind, gid = match.groups()
            if kind == "nd_group":
                if gid not in pool_nd_groups:
                    errors.append(f"{where}: nd_group {gid} nicht im Pool")
                else:
                    nd_msgs.setdefault(gid, []).append((session, key))
            else:
                if gid not in {p.pair_id for p in pool.hn_pairs}:
                    errors.append(f"{where}: hn_pair {gid} nicht im Pool")
                else:
                    hn_msgs.setdefault(gid, []).append((session, key))

        sessions.setdefault(session, []).append(msg)
        type_counts[true_type] += 1
        topic_sessions.setdefault(true_topic_id, set()).add(session)

    # Session sizes vs. plan
    sizes = Counter(len(msgs) for msgs in sessions.values())
    if sizes != Counter(plan):
        errors.append(f"Größenplan verletzt: {dict(sorted(sizes.items()))} != {dict(sorted(plan.items()))}")
    if sorted(sessions) != list(range(1, len(sessions) + 1)):
        errors.append(f"Session-Nummern nicht 1..{len(sessions)} fortlaufend")

    # Per-session checks
    for session, msgs in sorted(sessions.items()):
        where = f"Session {session}"
        expected_ids = [f"A_s{session:03d}_m{i:02d}" for i in range(1, len(msgs) + 1)]
        actual_ids = [m.get("id") for m in msgs]
        if actual_ids != expected_ids:
            errors.append(f"{where}: ids nicht fortlaufend {actual_ids[:3]}...")
        texts = [_norm(m["text"]) for m in msgs if isinstance(m.get("text"), str)]
        dupes = [t for t, c in Counter(texts).items() if c > 1]
        if dupes:
            errors.append(f"{where}: Text-Duplikat ({dupes[0][:40]!r})")
        per_topic = Counter(m["labels"]["true_topic_id"] for m in msgs)
        for tid, count in per_topic.items():
            if count < MIN_PER_TOPIC:
                errors.append(f"{where}: Thema {tid} nur {count} Msgs (<{MIN_PER_TOPIC})")
            if count > MAX_PER_TOPIC:
                errors.append(f"{where}: Thema {tid} hat {count} Msgs (>{MAX_PER_TOPIC})")
        types = {m["labels"]["true_type"] for m in msgs}
        if types != {"Frage", "Kommentar"}:
            errors.append(f"{where}: nicht beide Typen vertreten ({sorted(types)})")

    # ND groups: complete, co-located, session size >= 10
    for gid, expected_texts in sorted(pool_nd_groups.items()):
        members = nd_msgs.get(gid, [])
        if len(members) != len(expected_texts):
            errors.append(f"ND {gid}: {len(members)} Nachrichten statt {len(expected_texts)}")
            continue
        if len({s for s, _ in members}) != 1:
            errors.append(f"ND {gid}: nicht co-lokalisiert ({sorted({s for s, _ in members})})")
            continue
        session = members[0][0]
        if len(sessions[session]) < 10:
            errors.append(f"ND {gid}: Session {session} hat nur {len(sessions[session])} Msgs (<10)")
        if {t for _, t in members} != expected_texts:
            errors.append(f"ND {gid}: Textmenge weicht vom Pool ab")

    # HN pairs: complete, co-located, session size >= 20
    pool_hn_ids = {p.pair_id for p in pool.hn_pairs}
    for pid in sorted(pool_hn_ids):
        members = hn_msgs.get(pid, [])
        if len(members) != 2:
            errors.append(f"HN {pid}: {len(members)} Nachrichten statt 2")
            continue
        if len({s for s, _ in members}) != 1:
            errors.append(f"HN {pid}: nicht co-lokalisiert ({sorted({s for s, _ in members})})")
            continue
        session = members[0][0]
        if len(sessions[session]) < 20:
            errors.append(f"HN {pid}: Session {session} hat nur {len(sessions[session])} Msgs (<20)")

    # Topic coverage
    for topic_id in sorted(topics_by_id):
        if len(topic_sessions.get(topic_id, set())) < 2:
            errors.append(f"Thema {topic_id} in nur {len(topic_sessions.get(topic_id, set()))} Session(s)")

    # Global Frage share
    total = sum(type_counts.values())
    if total:
        share = type_counts["Frage"] / total
        if not (FRAGE_SHARE_RANGE[0] <= share <= FRAGE_SHARE_RANGE[1]):
            errors.append(f"Frage-Anteil {share:.3f} außerhalb {FRAGE_SHARE_RANGE}")

    # Reuse stats
    over = {t: c for t, c in reuse.items() if c > REUSE_WARNING_THRESHOLD}
    if over:
        warnings.append(
            f"{len(over)} Texte häufiger als {REUSE_WARNING_THRESHOLD}x verwendet"
        )
    counts = list(reuse.values()) or [0]
    stats = {
        "n_sessions": len(sessions),
        "n_messages": len(messages),
        "type_counts": dict(sorted(type_counts.items())),
        "style_counts": dict(sorted(style_counts.items())),
        "length_counts": dict(sorted(length_counts.items())),
        "reuse_median": sorted(counts)[len(counts) // 2],
        "reuse_max": max(counts),
        "nd_groups": len(nd_msgs),
        "hn_pairs": len(hn_msgs),
    }
    return {"errors": errors, "warnings": warnings, "stats": stats}


def main() -> int:
    if not Path(OUT_PATH).exists():
        print(f"❌ {OUT_PATH} existiert nicht — zuerst build_dataset ausführen")
        return 1
    messages = json.loads(Path(OUT_PATH).read_text(encoding="utf-8"))
    pool = load_pool()
    report = validate(messages, pool)
    for warning in report["warnings"]:
        print(f"  ⚠ {warning}")
    for error in report["errors"]:
        print(f"  ❌ {error}")
    if not report["errors"]:
        print(f"  ✅ datensatz_A ok — {report['stats']}")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
