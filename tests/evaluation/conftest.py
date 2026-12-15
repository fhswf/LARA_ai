"""Path setup for evaluation tests.

The ``evaluation`` package lives in the repo root (not part of the installed
``backend`` package), so the repo root must be importable when pytest runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MINI_PLAN = {6: 2, 12: 2, 20: 3, 42: 2}
N_VARIANTS = 16


def _variants(topic_id: int, nd_group: str | None = None, nd_size: int = 0):
    from evaluation.threshold_calibration.scripts.build_dataset import Variant

    variants = []
    for i in range(1, N_VARIANTS + 1):
        variants.append(
            Variant(
                id=f"T{topic_id:02d}_v{i:03d}",
                text=f"frage {i} zu thema {topic_id} bitte genau erklaeren",
                style="slang",
                length="mittel",
                nd_group=nd_group if i <= nd_size else None,
            )
        )
    return tuple(variants)


@pytest.fixture()
def mini_plan() -> dict[int, int]:
    return dict(MINI_PLAN)


@pytest.fixture()
def mini_pool():
    from evaluation.threshold_calibration.scripts.build_dataset import (
        HNPair,
        Pool,
        Topic,
    )

    topics = (
        Topic(1, "Thema Eins", "Frage", "Dom", _variants(1, "ND_T01_a", 3)),
        Topic(2, "Thema Zwei", "Frage", "Dom", _variants(2, "ND_T02_a", 4)),
        Topic(3, "Thema Drei", "Frage", "Dom", _variants(3)),
        Topic(4, "Thema Vier", "Frage", "Dom", _variants(4)),
        Topic(5, "Thema Fünf", "Kommentar", "Dom", _variants(5, "ND_T05_a", 3)),
        Topic(6, "Thema Sechs", "Kommentar", "Dom", _variants(6, "ND_T06_a", 4)),
    )
    hn = (
        HNPair("HN01", 1, 3, "hn text a zu thema eins", "hn text b zu thema drei", "lure"),
    )
    return Pool(topics=topics, hn_pairs=hn)


@pytest.fixture()
def synthetic_dataset(tmp_path):
    """2 Sessions (2 Themen, je 3 Msgs) mit synthetischem Embedding-Cache."""
    import numpy as np

    from evaluation.threshold_calibration.scripts.calib_common import (
        save_embedding_cache,
    )

    specs = {
        1: [(1, "Frage")] * 3 + [(2, "Frage")] * 3,
        2: [(1, "Kommentar")] * 3 + [(2, "Kommentar")] * 3,
    }
    base = {1: np.array([1.0, 0.0, 0.0]), 2: np.array([0.0, 1.0, 0.0])}
    rng = np.random.default_rng(3)
    messages, vectors = [], []
    for session, spec in specs.items():
        for pos, (topic, type_) in enumerate(spec, start=1):
            mid = f"A_s{session:03d}_m{pos:02d}"
            messages.append(
                {
                    "id": mid,
                    "session": session,
                    "text": f"text {mid}",
                    "labels": {
                        "true_is_spam": False,
                        "true_is_ood": False,
                        "true_is_multi_intent": False,
                        "true_type": type_,
                        "true_topic_id": topic,
                        "true_topic_label": f"Thema {topic}",
                    },
                    "notes": "",
                }
            )
            vectors.append(base[topic] + rng.normal(0, 0.01, 3))
    cache = tmp_path / "emb.json"
    save_embedding_cache(
        cache,
        "synthetic",
        3,
        [m["id"] for m in messages],
        np.asarray(vectors, dtype=np.float32),
    )
    return messages, cache
