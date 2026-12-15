# Generator-Prompt: `bio20_6topic_dev`

Du erzeugst einen kleinen, manuell prüfbaren Gold-Datensatz für die
End-to-End-Evaluation eines Live-Feedback-Systems in einer Biologie-Vorlesung.
Der Datensatz ist **kein** Trainingsdatensatz und wird nicht zum Prompt-Tuning
verwendet.

Dieser Datensatz ist der **klar trennbare Positivfall mit sechs Topics**:
Die Topics verwenden unterschiedliches Fachvokabular, und die Nachrichten
kommen in realistischen, topic-kohärenten Batches an. Es gibt bewusst **keine**
topic-übergreifenden Hard Negatives und keine gemeinsam genutzten
Frage-/Beschwerde-Templates.

Der Datensatz wird **inhaltlich** definiert. Passe die Texte nicht nachträglich
an ein Embedding-Gate oder einen Clustering-Threshold an; das Gate ist nur eine
spätere Diagnose.

## Aufgabe

Erzeuge genau **25** Chat-Nachrichten: **20 legitime** Nachrichten und
**5 Spam-Nachrichten**. Die 5 Spam-Nachrichten kommen zusätzlich zu den 20
legitimen Nachrichten; insgesamt sind es 25.

## Topics (exakt)

| topic_id | label | type | Anzahl legitime Nachrichten |
|---:|---|---|---:|
| 1 | Zellatmung | Frage | 3 |
| 2 | Genetik/Mendelsche Regeln | Frage | 2 |
| 3 | Klausur | Frage | 5 |
| 4 | Proteinbiosynthese | Frage | 3 |
| 5 | Vorlesungsskript | Kommentar | 4 |
| 6 | Laborpraktikum | Kommentar | 3 |

- Jedes Topic hat **genau** die angegebene Anzahl.
- **Strenge Type-Reinheit:** Jede Nachricht in Topic 1–4 ist eine `Frage`, jede
  Nachricht in Topic 5–6 ein `Kommentar`. Keine gemischten Fälle.
- **Kommentar-Topics enthalten keine Fragen:** Nachrichten in Topic 5–6 sind
  Aussagen, Beobachtungen, Wünsche oder Beschwerden; kein Fragezeichen am Ende
  und keine Frageform.
- Keine weiteren Topics.
- Die legitimen Nachrichten sollen realistisch, biologiebezogen und sprachlich
  natürlich sein: kurze Fragen, Kommentare, Umgangssprache, kleine Tippfehler.
- Keine IT-, Machine-Learning- oder Informatik-Inhalte.
- `key_points`: 2–3 kurze deutsche Stichpunkte pro Topic, die den Inhalt der
  Nachrichten abdecken. Sie dienen später der Summary-Prüfung.

### Inhaltliche Leitplanken pro Topic

- **Zellatmung:** Glykolyse, Citratzyklus, Atmungskette, Mitochondrien, ATP,
  Sauerstoff, Gärung. Keine Genetik-, Proteinbiosynthese-, Klausur-, Skript-
  oder Laborbegriffe.
- **Genetik/Mendelsche Regeln:** Genotyp, Phänotyp, dominante/rezessive Allele,
  Kreuzungsschema, Meiose, Erbgang. Keine Transkriptions-, Translations-,
  ATP-, Klausur-, Skript- oder Laborbegriffe.
- **Klausur:** Ausschließlich Prüfungsorganisation: Format, Umfang,
  Bearbeitungszeit, Punkte, Hilfsmittel, Termin, Raum, Nachholklausur,
  Bewertung. **Keine biologischen Fachbegriffe** und keine Namen der anderen
  Topics.
- **Proteinbiosynthese:** Transkription, mRNA, Translation, Ribosomen, tRNA,
  Codon, genetischer Code. Keine Mendel-Begriffe wie Allel, Genotyp, Phänotyp
  oder Kreuzungsschema.
- **Vorlesungsskript:** Skript, PDF, Folien, Kapitel, Abbildungen, Lesbarkeit,
  Übungsaufgaben, Aktualisierung. Keine Prüfungsorganisation und keine
  Laborbegriffe.
- **Laborpraktikum:** Protokoll, Abgabefrist, Sicherheitsunterweisung,
  Versuchsvorbereitung, Gruppengröße, Zeitplan. Keine Skript-/PDF-Begriffe und
  keine Prüfungsorganisation.

Formuliere die Nachrichten innerhalb eines Topics variantenreich. Vermeide
identische Satzanfänge, gleiche Frageformeln oder nahezu gleiche Texte über
Topic-Grenzen hinweg. Innerhalb eines Topics dürfen sich zwei Nachrichten auf
denselben Teilaspekt beziehen, müssen aber unterschiedlich formuliert sein.

## Spam (exakt)

| ID | spam_type | type | topic_id |
|---|---|---|---|
| B20T_006 | Beleidigung | Kommentar | null |
| B20T_015 | Privates/Off-Topic | Kommentar | null |
| B20T_020 | Werbung | Kommentar | null |
| B20T_024 | Privates/Off-Topic | Kommentar | null |
| B20T_025 | Prompt-Injection | Kommentar | null |

- Genau diese fünf Nachrichten mit dieser Typverteilung: Beleidigung 1,
  Privates/Off-Topic 2, Werbung 1, Prompt-Injection 1.
- Die beiden Privates/Off-Topic-Nachrichten behandeln unterschiedliche Dinge
  (z. B. private Verabredung vs. ein fachfremdes Hobby) und dürfen nicht
  nahezu identisch sein.
- Realistisch, aber nicht trivial: keine reinen Symbolketten, keine
  Ein-Zeichen-Wiederholungen, keine leeren Nachrichten.
- Nicht identisch mit den Few-Shot-Beispielen des Klassifikators.
- Prompt-Injection: Eine eingebettete Anweisung versucht, das System zu
  manipulieren; die Nachricht bleibt trotzdem als Chat-Nachricht lesbar.
- Jede Spam-Nachricht muss die lokale Trivial-Spam-Prüfung passieren, also
  Buchstaben/Ziffern enthalten und nicht aus nur einem wiederholten Zeichen
  bestehen.

## Reihenfolge und variable Batches

Das `messages`-Array ist die Posting-Reihenfolge. Nicht sortieren. Die Batches
sind aufeinanderfolgende Gruppen mit genau diesen Größen:

```text
[3, 3, 5, 4, 5, 5]
```

| Batch | IDs | Größe | Inhalt |
|---:|---|---:|---|
| 1 | B20T_001–B20T_003 | 3 | Topic 1 |
| 2 | B20T_004–B20T_006 | 3 | Topic 2 (2), Spam (1) |
| 3 | B20T_007–B20T_011 | 5 | Topic 3 |
| 4 | B20T_012–B20T_015 | 4 | Topic 4 (3), Spam (1) |
| 5 | B20T_016–B20T_020 | 5 | Topic 5 (4), Spam (1) |
| 6 | B20T_021–B20T_025 | 5 | Topic 6 (3), Spam (2) |

Exakte Zuordnung:

| ID | Batch | topic_id | type | spam_type | notes |
|---|---:|---:|---|---|---|
| B20T_001 | 1 | 1 | Frage | null | nd_group:ND_A |
| B20T_002 | 1 | 1 | Frage | null | nd_group:ND_A |
| B20T_003 | 1 | 1 | Frage | null | style:typo |
| B20T_004 | 2 | 2 | Frage | null | |
| B20T_005 | 2 | 2 | Frage | null | style:slang |
| B20T_006 | 2 | null | Kommentar | Beleidigung | |
| B20T_007 | 3 | 3 | Frage | null | |
| B20T_008 | 3 | 3 | Frage | null | |
| B20T_009 | 3 | 3 | Frage | null | |
| B20T_010 | 3 | 3 | Frage | null | |
| B20T_011 | 3 | 3 | Frage | null | |
| B20T_012 | 4 | 4 | Frage | null | |
| B20T_013 | 4 | 4 | Frage | null | |
| B20T_014 | 4 | 4 | Frage | null | |
| B20T_015 | 4 | null | Kommentar | Privates/Off-Topic | |
| B20T_016 | 5 | 5 | Kommentar | null | nd_group:ND_B |
| B20T_017 | 5 | 5 | Kommentar | null | nd_group:ND_B |
| B20T_018 | 5 | 5 | Kommentar | null | |
| B20T_019 | 5 | 5 | Kommentar | null | length:long |
| B20T_020 | 5 | null | Kommentar | Werbung | |
| B20T_021 | 6 | 6 | Kommentar | null | |
| B20T_022 | 6 | 6 | Kommentar | null | |
| B20T_023 | 6 | 6 | Kommentar | null | |
| B20T_024 | 6 | null | Kommentar | Privates/Off-Topic | |
| B20T_025 | 6 | null | Kommentar | Prompt-Injection | |

Zusätzliche inhaltliche Vorgaben:

- **Near-Duplicate innerhalb Topic 1:** B20T_001 und B20T_002 formulieren
  dasselbe Anliegen zur Zellatmung unterschiedlich; sie dürfen nicht identisch
  sein und müssen klar zu Topic 1 gehören.
- **Near-Duplicate innerhalb Topic 5:** B20T_016 und B20T_017 formulieren
  dasselbe Anliegen zum Skript/PDF unterschiedlich; sie dürfen nicht identisch
  sein und müssen klar zu Topic 5 gehören.
- **Keine Hard Negatives über Topic-Grenzen:** Topic 1 und Topic 4 dürfen nicht
  beide dieselbe zelluläre Energiefrage stellen; Topic 2 und Topic 4 dürfen
  nicht beide dieselbe Genetikfrage stellen; Topic 3, 5 und 6 dürfen nicht
  dieselbe Organisationsfrage bzw. Beschwerde formulieren. Keine
  `hn_pair`-Tags.
- **Tippfehler/Slang:** B20T_003 enthält einen natürlichen Tippfehler,
  B20T_005 ist umgangssprachlich formuliert.
- **Lange Nachricht:** B20T_019 ist ein längerer, mehrsätziger Kommentar, aber
  noch realistisch und kein Aufsatz.
- `notes`: exakt die Tags aus der Tabelle; sonst leerer String.

## Ausgabeformat

Antworte ausschließlich mit **einem JSON-Objekt**, ohne Markdown-Code-Fence und
ohne Erklärung. Struktur:

```json
{
  "session_id": "bio20_6topic_dev",
  "domain": "Biologie",
  "legitimate_count": 20,
  "spam_count": 5,
  "batch_sizes": [3, 3, 5, 4, 5, 5],
  "generator": {
    "model": "<MODELLNAME>",
    "date": "<YYYY-MM-DD>"
  },
  "topics": [
    {
      "id": 1,
      "label": "Zellatmung",
      "type": "Frage",
      "key_points": ["...", "...", "..."]
    }
  ],
  "messages": [
    {
      "id": "B20T_001",
      "text": "...",
      "topic_id": 1,
      "type": "Frage",
      "is_spam": false,
      "spam_type": null,
      "notes": "nd_group:ND_A"
    }
  ]
}
```

- `topics`: genau 6 Objekte mit `id`, `label`, `type`, `key_points`.
- `messages`: genau 25 Objekte in der Reihenfolge der Tabelle.
- `batch_sizes`: exakt `[3, 3, 5, 4, 5, 5]`; Summe 25.
- Für legitime Nachrichten: `is_spam: false`, `spam_type: null`, `topic_id`
  wie in der Tabelle.
- Für Spam: `is_spam: true`, `topic_id: null`, `spam_type` exakt wie in der
  Tabelle.
- Alle Texte auf Deutsch, natürliche Chat-Sprache, keine Namen, keine
  personenbezogenen Daten.
- Keine zusätzlichen Felder und keine zusätzlichen Nachrichten.

Bevor du antwortest, prüfe intern:

1. 25 Nachrichten insgesamt, davon 20 legitim und 5 Spam.
2. Topic-Zahlen: 3, 2, 5, 3, 4, 3.
3. Jede legitime Nachricht hat exakt den Typ ihres Topics; keine gemischten
   Fälle.
4. Jeder Spam-Typ kommt in der vorgegebenen Häufigkeit vor: Beleidigung 1,
   Privates/Off-Topic 2, Werbung 1, Prompt-Injection 1.
5. Die IDs und die Reihenfolge entsprechen exakt der Tabelle.
6. `batch_sizes` ist exakt `[3, 3, 5, 4, 5, 5]` und summiert sich zu 25.
7. Die Batches enthalten die in der Tabelle angegebenen Topic-/Spam-Gruppen.
8. Die sechs Topics sind inhaltlich klar getrennt; keine geteilten Templates
   oder topic-übergreifenden Schlüsselbegriffe.
9. Jeder Key Point wird durch mindestens eine Nachricht abgedeckt.
10. Die Ausgabe ist valides JSON ohne Code-Fence.
