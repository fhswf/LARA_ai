#!/usr/bin/env python3
"""Checker für eine Pool-Themendatei (datensatz_A Authoring).

Prüft Schema, Zählungen, IDs, Stil-/Längen-Lint, Duplikate und ND-Gruppen.
Exit-Code 0 = ok (Warnungen erlaubt), 1 = Fehler.

Usage:
    uv run python -m evaluation.threshold_calibration.scripts.check_topic_file <datei>...
    uv run python -m evaluation.threshold_calibration.scripts.check_topic_file --json <datei>...
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ALLOWED_STYLES = {"slang", "formal", "typo", "mischung", "crossref"}
ALLOWED_LENGTHS = {"kurz", "mittel", "lang"}
REQUIRED_COUNT = {"Frage": 65, "Kommentar": 55}
MIN_TEXT_LEN = 8
MAX_TEXT_LEN = 300

ID_RE = re.compile(r"^T(\d{2})_v(\d{3})$")
ND_RE = re.compile(r"^ND_T(\d{2})_[ab]$")

# Emojis/Symbole + Pfeile/Variation-Selector (bewusst breit)
EMOJI_RE = re.compile(
    "["
    "\U0001f300-\U0001faff"
    "\U00002600-\U000027bf"
    "\U0001f000-\U0001f2ff"
    "\u2190-\u21ff"
    "\u2b00-\u2bff"
    "\ufe0f"
    "\u2705\u274c\u2714\u2764"
    "]"
)
MATH_CHARS = set("λΛσΣπθαβμ≤≥≠≈×·√∈∪∩∀∃∞²³∫∂→←⇒⇔±÷")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()


def check_file(path: Path) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"file": str(path), "errors": [f"JSON nicht lesbar: {exc}"], "warnings": [], "stats": {}}

    if not isinstance(data, dict):
        return {"file": str(path), "errors": ["Top-Level muss ein JSON-Objekt sein"], "warnings": [], "stats": {}}

    topic_id = data.get("topic_id")
    topic_label = data.get("topic_label")
    type_ = data.get("type")
    domain = data.get("domain")
    variants = data.get("variants")

    if not isinstance(topic_id, int) or not (1 <= topic_id <= 19):
        errors.append(f"topic_id muss int 1..19 sein, ist {topic_id!r}")
    if not isinstance(topic_label, str) or not topic_label.strip():
        errors.append("topic_label fehlt/leer")
    if type_ not in REQUIRED_COUNT:
        errors.append(f"type muss 'Frage' oder 'Kommentar' sein, ist {type_!r}")
    if not isinstance(domain, str) or not domain.strip():
        errors.append("domain fehlt/leer")
    if not isinstance(variants, list):
        errors.append("variants muss eine Liste sein")
        return {"file": str(path), "errors": errors, "warnings": warnings, "stats": stats}

    if type_ in REQUIRED_COUNT:
        expected = REQUIRED_COUNT[type_]
        if len(variants) != expected:
            errors.append(f"variants: {len(variants)} statt exakt {expected} für {type_}")

    seen_ids: set[str] = set()
    seen_texts: dict[str, str] = {}
    style_counts: Counter = Counter()
    length_counts: Counter = Counter()
    nd_groups: dict[str, list[str]] = {}
    expected_seq = 0

    prefix = f"T{topic_id:02d}_" if isinstance(topic_id, int) else ""

    for pos, item in enumerate(variants, start=1):
        where = f"variants[{pos}]"
        if not isinstance(item, dict):
            errors.append(f"{where}: kein Objekt")
            continue
        vid = item.get("id")
        text = item.get("text")
        style = item.get("style")
        length = item.get("length")
        nd = item.get("nd_group")

        m = ID_RE.match(vid) if isinstance(vid, str) else None
        if not m:
            errors.append(f"{where}: id {vid!r} verletzt Muster T<NN>_v<NNN>")
        else:
            if prefix and not vid.startswith(prefix):
                errors.append(f"{where}: id {vid} passt nicht zu topic_id {topic_id}")
            expected_seq += 1
            if int(m.group(2)) != expected_seq:
                errors.append(f"{where}: id {vid} nicht fortlaufend (erwartet v{expected_seq:03d})")
        if isinstance(vid, str):
            if vid in seen_ids:
                errors.append(f"{where}: doppelte id {vid}")
            seen_ids.add(vid)

        if not isinstance(text, str):
            errors.append(f"{where}: text fehlt")
            continue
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
        norm = _norm(text)
        if norm in seen_texts:
            errors.append(f"{where}: Text-Duplikat mit {seen_texts[norm]}")
        else:
            seen_texts[norm] = vid if isinstance(vid, str) else where
        if isinstance(topic_label, str) and topic_label.casefold() in text.casefold():
            warnings.append(f"{where}: topic_label wörtlich im Text")

        if style not in ALLOWED_STYLES:
            errors.append(f"{where}: style {style!r} ungültig")
        else:
            style_counts[style] += 1
        if length not in ALLOWED_LENGTHS:
            errors.append(f"{where}: length {length!r} ungültig")
        else:
            length_counts[length] += 1
            if length == "kurz" and len(text) >= 40:
                warnings.append(f"{where}: length=kurz, aber {len(text)} Zeichen")
            if length == "mittel" and not (40 <= len(text) <= 90):
                warnings.append(f"{where}: length=mittel, aber {len(text)} Zeichen")
            if length == "lang" and len(text) <= 90:
                warnings.append(f"{where}: length=lang, aber nur {len(text)} Zeichen")

        if nd is not None:
            if not isinstance(nd, str) or not ND_RE.match(nd):
                errors.append(f"{where}: nd_group {nd!r} verletzt Muster ND_T<NN>_<a|b>")
            elif isinstance(topic_id, int) and not nd.startswith(f"ND_T{topic_id:02d}_"):
                errors.append(f"{where}: nd_group {nd} passt nicht zu topic_id {topic_id}")
            else:
                nd_groups.setdefault(nd, []).append(vid if isinstance(vid, str) else where)

    if nd_groups:
        if len(nd_groups) != 2:
            errors.append(f"ND: {len(nd_groups)} Gruppen statt genau 2 ({sorted(nd_groups)})")
        for gid, members in sorted(nd_groups.items()):
            if len(members) not in (3, 4):
                errors.append(f"ND {gid}: {len(members)} Mitglieder (erlaubt 3–4)")

    n = len(variants) or 1
    slang_share = style_counts["slang"] / n
    kurz_share = length_counts["kurz"] / n
    lang_share = length_counts["lang"] / n
    if type_ in REQUIRED_COUNT:
        if not (0.25 <= slang_share <= 0.55):
            warnings.append(f"Stil: slang-Anteil {slang_share:.0%} außerhalb 25–55%")
        if not (0.25 <= kurz_share <= 0.55):
            warnings.append(f"Länge: kurz-Anteil {kurz_share:.0%} außerhalb 25–55%")
        if not (0.08 <= lang_share <= 0.25):
            warnings.append(f"Länge: lang-Anteil {lang_share:.0%} außerhalb 8–25%")

    stats = {
        "topic_id": topic_id,
        "type": type_,
        "n_variants": len(variants),
        "styles": dict(sorted(style_counts.items())),
        "lengths": dict(sorted(length_counts.items())),
        "nd_groups": {g: len(m) for g, m in sorted(nd_groups.items())},
    }
    return {"file": str(path), "errors": errors, "warnings": warnings, "stats": stats}


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if a != "--json"]
    as_json = "--json" in argv[1:]
    if not args:
        print(__doc__)
        return 2
    results = [check_file(Path(a)) for a in args]
    if as_json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        for res in results:
            print(f"== {res['file']}")
            for w in res["warnings"]:
                print(f"  ⚠ {w}")
            for e in res["errors"]:
                print(f"  ❌ {e}")
            if not res["errors"]:
                s = res["stats"]
                print(f"  ✅ ok — {s.get('n_variants')} Varianten, styles={s.get('styles')}, "
                      f"lengths={s.get('lengths')}, nd={s.get('nd_groups')}")
    return 1 if any(r["errors"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
