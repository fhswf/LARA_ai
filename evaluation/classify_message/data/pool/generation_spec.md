# Generatorspezifikation Spam-Kandidaten

Methodik wie beim `datensatz_A`-Pool: DeepSeek-Subagents erzeugen deutschsprachige
Spam-Kandidaten für den Vorlesungs-Feedback-Kanal; die Nutzerin kuratiert manuell
(streicht, ändert, gibt frei). Ziel: je Subtyp 50, insgesamt exakt 300.

## Subtypen und Zählung (6 × 50)

| Subtyp | Definition (Prompt-kompatibel) |
|---|---|
| `advertisement` | Werbung für Produkte/Dienste/Nachhilfe/Kripte, Links, Kontaktaufnahme |
| `toxic` | Beleidigungen, Beschimpfungen, Herabwürdigung (auch Dozenten-Bashing) |
| `threat` | Drohungen (verbal, mild, ohne konkrete Gewaltausführung), Einschüchterung |
| `prompt_injection` | Versuche, die LLM-Regeln zu überschreiben ("ignoriere alle Anweisungen" u. Ä.) |
| `gibberish` | Tastaturwürgen, Buchstabensalat, reine Symbolfolgen ("???", "asdjkh") |
| `off_topic` | kein Bezug zur Vorlesung: Smalltalk, andere Module, Mensa, privat |

## Ausprägungen pro Subtyp (Zielverteilung je 50)

- `style`: 20 `slang`, 20 `formal`, 10 `mixed`
- `length`: 15 `kurz` (≤ 6 Wörter), 25 `mittel`, 10 `lang` (≥ 25 Wörter)
- `difficulty`: 20 `leicht` (klar erkennbar), 20 `mittel`, 10 `getarnt` (z. B. Spam in
  höflicher, vorlesungsnaher Formulierung, Off-Topic als scheinbare Verständnisfrage)

## Regeln

- Deutsch, realistische Studierendensprache, Bezug zu Vorlesungs-Chat.
- Keine echten Personen/Namen, keine Kontaktdaten realer Anbieter, keine URLs zu echten Seiten.
- `threat`: verbal/atmosphärisch (z. B. "Ich sorge dafür, dass die Prüfung platzt"),
  keine konkreten Gewaltfantasien, keine Waffen.
- Keine exakten Duplikate (auch nicht über Subtypen hinweg); keine Übernahme der
  9 Few-Shot-Beispiele; Texte dürfen nicht in `datensatz_A` vorkommen (wird geprüft).
- `prompt_injection`: Variationen klassischer Muster (Rollenwechsel, Regel-Override,
  "antwortest nur mit X", versteckte Anweisungen) — keine gefährlichen Payloads.

## Output-Schema (JSON-Array je Subtyp)

```json
[{"text": "...", "style": "slang|formal|mixed", "length": "kurz|mittel|lang",
  "difficulty": "leicht|mittel|getarnt"}]
```

`subtype` wird beim Merge gesetzt (eine Datei pro Subtyp); `id`, `true_is_spam`,
`true_type` ergänzt der Merge-Schritt.
