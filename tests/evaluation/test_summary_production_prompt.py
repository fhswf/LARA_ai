"""Pin the production cluster-summary prompt to the unevaluated V3 prompt."""

from __future__ import annotations

from backend.services.llm_gateway import CLUSTER_SUMMARY_SYSTEM_PROMPT
from evaluation.summarize_cluster.luna_summary_eval.scripts.eval_common import (
    PROMPT_V3 as EVAL_PROMPT_V3,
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


def test_production_prompt_matches_v3_prompt() -> None:
    assert CLUSTER_SUMMARY_SYSTEM_PROMPT == PROMPT_V3


def test_v3_prompt_is_canonical_and_contains_bold_rule() -> None:
    assert EVAL_PROMPT_V3 == PROMPT_V3
    assert "**Oberbegriff:**" in PROMPT_V3
    assert "Schlusszeichen" not in PROMPT_V3
    assert "kein Punkt" not in PROMPT_V3
    assert "vollständiger Satz" not in PROMPT_V3
