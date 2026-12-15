#!/usr/bin/env python3
"""Deterministischer Builder für ``datensatz_A`` (Threshold-Kalibrierung).

Erzeugt 100 Sessions gemäß Größenplan (Seed 42) aus dem Pool
(19 Themendateien + Hard-Negative-Paaren). Bundle-Verteilung, Themenwahl,
Slot-Allokation, Least-Used-First-Variantenwahl und Reihenfolge sind seeded
und damit byte-deterministisch.

Usage:
    uv run python -m evaluation.threshold_calibration.scripts.build_dataset
"""

from __future__ import annotations

import hashlib
import json
import random
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

CAL_DIR = Path(__file__).resolve().parents[1]
SMALL_DIR = CAL_DIR / "embeddings_small"
POOL_DIR = SMALL_DIR / "data" / "pool"
TOPICS_DIR = POOL_DIR / "topics"
HN_PATH = POOL_DIR / "hard_negatives.json"
OUT_PATH = SMALL_DIR / "data" / "datensatz_A.json"
META_PATH = SMALL_DIR / "data" / "datensatz_A.meta.json"

SIZE_PLAN: dict[int, int] = {
    6: 3, 8: 3, 10: 4, 12: 4, 14: 4, 16: 3, 18: 3,
    20: 6, 22: 6, 25: 7, 28: 6, 30: 7, 32: 6, 35: 6, 38: 6, 40: 6,
    42: 4, 45: 4, 48: 3, 52: 3, 55: 3, 60: 3,
}

TOPIC_TYPES = ("Frage", "Kommentar")
MAX_PER_TOPIC = 8
MIN_PER_TOPIC = 2
ND_MIN_SESSION_SIZE = 10
HN_MIN_SESSION_SIZE = 20
FRAGE_SHARE_RANGE = (0.55, 0.65)

KLEIN_CHOICES = (2, 3)
MITTEL_CHOICES = (3, 4, 5)
GROSS_CHOICES = (5, 6, 7)


@dataclass(frozen=True)
class Variant:
    id: str
    text: str
    style: str
    length: str
    nd_group: str | None = None


@dataclass(frozen=True)
class Topic:
    topic_id: int
    topic_label: str
    type: str
    domain: str
    variants: tuple[Variant, ...]


@dataclass(frozen=True)
class HNPair:
    pair_id: str
    topic_a: int
    topic_b: int
    msg_a: str
    msg_b: str
    lure: str


@dataclass(frozen=True)
class Pool:
    topics: tuple[Topic, ...]
    hn_pairs: tuple[HNPair, ...]

    def topic(self, topic_id: int) -> Topic:
        for t in self.topics:
            if t.topic_id == topic_id:
                return t
        raise KeyError(f"topic {topic_id} not in pool")


@dataclass(frozen=True)
class _Entry:
    topic_id: int
    text: str
    tag: str
    variant_id: str | None = None


@dataclass(frozen=True)
class _Bundle:
    bundle_id: str
    kind: str  # "nd" | "hn"
    anchors: tuple[int, ...]
    entries: tuple[_Entry, ...]


def load_pool(topics_dir: Path = TOPICS_DIR, hn_path: Path = HN_PATH) -> Pool:
    topics: list[Topic] = []
    for path in sorted(Path(topics_dir).glob("T*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        variants = tuple(
            Variant(
                id=v["id"],
                text=v["text"],
                style=v["style"],
                length=v["length"],
                nd_group=v.get("nd_group"),
            )
            for v in data["variants"]
        )
        topics.append(
            Topic(
                topic_id=int(data["topic_id"]),
                topic_label=data["topic_label"],
                type=data["type"],
                domain=data["domain"],
                variants=variants,
            )
        )
    topics.sort(key=lambda t: t.topic_id)
    hn_data = json.loads(Path(hn_path).read_text(encoding="utf-8"))
    hn_pairs = tuple(
        HNPair(
            pair_id=p["pair_id"],
            topic_a=int(p["topic_a"]),
            topic_b=int(p["topic_b"]),
            msg_a=p["msg_a"],
            msg_b=p["msg_b"],
            lure=p.get("lure", ""),
        )
        for p in hn_data["pairs"]
    )
    return Pool(topics=tuple(topics), hn_pairs=hn_pairs)


def _collect_bundles(pool: Pool) -> list[_Bundle]:
    bundles: list[_Bundle] = []
    for pair in pool.hn_pairs:
        bundles.append(
            _Bundle(
                bundle_id=pair.pair_id,
                kind="hn",
                anchors=(pair.topic_a, pair.topic_b),
                entries=(
                    _Entry(pair.topic_a, pair.msg_a, f"hn_pair:{pair.pair_id}"),
                    _Entry(pair.topic_b, pair.msg_b, f"hn_pair:{pair.pair_id}"),
                ),
            )
        )
    for topic in pool.topics:
        groups: dict[str, list[Variant]] = {}
        for variant in topic.variants:
            if variant.nd_group:
                groups.setdefault(variant.nd_group, []).append(variant)
        for group_id in sorted(groups):
            bundles.append(
                _Bundle(
                    bundle_id=group_id,
                    kind="nd",
                    anchors=(topic.topic_id,),
                    entries=tuple(
                        _Entry(topic.topic_id, v.text, f"nd_group:{group_id}", v.id)
                        for v in groups[group_id]
                    ),
                )
            )
    return bundles


def _assign_bundles(
    bundles: list[_Bundle],
    sizes: list[int],
    rng: random.Random,
) -> dict[int, _Bundle]:
    nd_eligible = [i for i, size in enumerate(sizes, start=1) if size >= ND_MIN_SESSION_SIZE]
    hn_eligible = [i for i, size in enumerate(sizes, start=1) if size >= HN_MIN_SESSION_SIZE]
    rng.shuffle(nd_eligible)
    rng.shuffle(hn_eligible)
    used: set[int] = set()
    assignment: dict[int, _Bundle] = {}
    for bundle in sorted(bundles, key=lambda b: b.bundle_id):
        eligible = hn_eligible if bundle.kind == "hn" else nd_eligible
        for session in eligible:
            if session not in used:
                used.add(session)
                assignment[session] = bundle
                break
        else:
            raise RuntimeError(f"keine freie Session für Bundle {bundle.bundle_id}")
    return assignment


def _band_choices(size: int) -> tuple[int, ...]:
    if size < 20:
        return KLEIN_CHOICES
    if size < 42:
        return MITTEL_CHOICES
    return GROSS_CHOICES


def _choose_topics(
    pool: Pool, rng: random.Random, k: int, anchors: tuple[int, ...]
) -> list[int]:
    chosen: list[int] = list(dict.fromkeys(anchors))
    missing = [t for t in TOPIC_TYPES if t not in {pool.topic(c).type for c in chosen}]
    for wanted in missing:
        candidates = [
            t.topic_id for t in pool.topics if t.type == wanted and t.topic_id not in chosen
        ]
        if candidates:
            chosen.append(rng.choice(candidates))
    while len(chosen) < k:
        candidates = [t.topic_id for t in pool.topics if t.topic_id not in chosen]
        if not candidates:
            break
        chosen.append(rng.choice(candidates))
    return chosen


def _allocate_slots(
    chosen: list[int],
    topic_types: dict[int, str],
    forced: dict[int, list[_Entry]],
    size: int,
    rng: random.Random,
) -> dict[int, int]:
    alloc = {
        tid: min(MAX_PER_TOPIC, max(MIN_PER_TOPIC, len(forced.get(tid, []))))
        for tid in chosen
    }
    frage_ids = [t for t in chosen if topic_types[t] == "Frage"]
    kom_ids = [t for t in chosen if topic_types[t] == "Kommentar"]
    min_frage = sum(alloc[t] for t in frage_ids)
    min_kom = sum(alloc[t] for t in kom_ids)
    target = round(size * rng.uniform(*FRAGE_SHARE_RANGE))
    if kom_ids:
        target = max(min_frage, min(target, size - min_kom))
        target = min(target, MAX_PER_TOPIC * len(frage_ids))
        target = max(target, size - MAX_PER_TOPIC * len(kom_ids))
    else:
        target = size

    def fill(ids: list[int], goal: int) -> None:
        while sum(alloc[t] for t in ids) < goal:
            candidates = [t for t in ids if alloc[t] < MAX_PER_TOPIC]
            if not candidates:
                return
            alloc[rng.choice(candidates)] += 1

    fill(frage_ids, target)
    fill(kom_ids, size - target)
    while sum(alloc.values()) < size:
        candidates = [t for t in chosen if alloc[t] < MAX_PER_TOPIC]
        if not candidates:
            raise RuntimeError("Slot-Allokation nicht möglich (Caps)")
        alloc[rng.choice(candidates)] += 1
    return alloc


def _pick_variants(
    topic: Topic,
    need: int,
    session_texts: set[str],
    usage: Counter,
    rng: random.Random,
) -> list[Variant]:
    picked: list[Variant] = []
    for _ in range(need):
        candidates = [
            v for v in topic.variants if v.nd_group is None and v.text not in session_texts
        ]
        if not candidates:
            raise RuntimeError(f"Varianten erschöpft für Thema {topic.topic_id}")
        variant = min(candidates, key=lambda v: (usage[v.id], v.id))
        usage[variant.id] += 1
        session_texts.add(variant.text)
        picked.append(variant)
    return picked


def _session_messages(
    session: int,
    size: int,
    bundle: _Bundle | None,
    pool: Pool,
    rng: random.Random,
    usage: Counter,
) -> list[dict]:
    topic_types = {t.topic_id: t.type for t in pool.topics}
    anchors = bundle.anchors if bundle else ()
    k = rng.choice(_band_choices(size))
    k_min = -(-size // MAX_PER_TOPIC)  # Cap 8/Thema muss die Session tragen können
    k = min(max(k, len(anchors), k_min), len(pool.topics))
    chosen = _choose_topics(pool, rng, k, anchors)

    forced: dict[int, list[_Entry]] = {}
    if bundle:
        for entry in bundle.entries:
            forced.setdefault(entry.topic_id, []).append(entry)

    alloc = _allocate_slots(chosen, topic_types, forced, size, rng)

    session_texts: set[str] = set()
    entries: list[tuple[_Entry, Topic]] = []
    for tid in chosen:
        topic = pool.topic(tid)
        topic_entries: list[_Entry] = []
        forced_here = forced.get(tid, [])
        for entry in forced_here:
            session_texts.add(entry.text)
            if entry.variant_id:
                usage[entry.variant_id] += 1
            topic_entries.append(entry)
        need = alloc[tid] - len(forced_here)
        for variant in _pick_variants(topic, need, session_texts, usage, rng):
            topic_entries.append(_Entry(tid, variant.text, "", variant.id))
        rng.shuffle(topic_entries)
        entries.extend((entry, topic) for entry in topic_entries)

    rng.shuffle(entries)
    messages = []
    for position, (entry, topic) in enumerate(entries, start=1):
        messages.append(
            {
                "id": f"A_s{session:03d}_m{position:02d}",
                "session": session,
                "text": entry.text,
                "labels": {
                    "true_is_spam": False,
                    "true_is_ood": False,
                    "true_is_multi_intent": False,
                    "true_type": topic.type,
                    "true_topic_id": topic.topic_id,
                    "true_topic_label": topic.topic_label,
                },
                "notes": entry.tag,
            }
        )
    return messages


def build(
    pool: Pool,
    seed: int = 42,
    size_plan: dict[int, int] | None = None,
) -> list[dict]:
    plan = dict(size_plan or SIZE_PLAN)
    sizes = sorted(size for size, count in plan.items() for _ in range(count))
    rng = random.Random(seed)
    bundles = _collect_bundles(pool)
    assignment = _assign_bundles(bundles, sizes, rng)
    usage: Counter = Counter()
    messages: list[dict] = []
    for session, size in enumerate(sizes, start=1):
        messages.extend(
            _session_messages(session, size, assignment.get(session), pool, rng, usage)
        )
    return messages


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    pool = load_pool()
    messages = build(pool)
    OUT_PATH.write_text(
        json.dumps(messages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    sizes = Counter(m["session"] for m in messages)
    types = Counter(m["labels"]["true_type"] for m in messages)
    reuse = statistics.median(
        [1] + [v for v in Counter(m["text"] for m in messages).values()]
    )
    pool_files = {
        path.name: _sha256(path)
        for path in sorted(TOPICS_DIR.glob("T*.json")) + [HN_PATH]
    }
    meta = {
        "seed": 42,
        "generated_at": datetime.now(UTC).isoformat(),
        "n_sessions": len(sizes),
        "n_messages": len(messages),
        "size_plan": SIZE_PLAN,
        "pool_files": pool_files,
        "bundles": {
            "nd_groups": sum(
                1 for b in _collect_bundles(pool) if b.kind == "nd"
            ),
            "hn_pairs": sum(
                1 for b in _collect_bundles(pool) if b.kind == "hn"
            ),
        },
        "reuse": {
            "median": reuse,
            "max": max(Counter(m["text"] for m in messages).values()),
        },
        "type_counts": dict(sorted(types.items())),
    }
    META_PATH.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"datensatz_A: {len(sizes)} Sessions, {len(messages)} Nachrichten")
    print(f"  Typen: {dict(sorted(types.items()))}")
    print(f"  Reuse-Median: {reuse}")
    print(f"  Geschrieben: {OUT_PATH}")
    print(f"  Meta: {META_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
