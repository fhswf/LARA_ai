# Generator-Prompt: `bio50_7topic_dev`

Du erzeugst einen manuell prüfbaren Gold-Datensatz für die End-to-End-Evaluation
eines Live-Feedback-Systems in einer Biologie-Vorlesung. Der Datensatz ist
**kein** Trainingsdatensatz und wird nicht zum Prompt-Tuning verwendet.

Dieser Datensatz ist der **Skalierungstest mit sieben Topics**: doppelt so viele
legitime Nachrichten wie im 20er-Datensatz, aber weiterhin klar getrennte
Topics. Die Topics verwenden unterschiedliches Fachvokabular, und die
Nachrichten kommen in realistischen, topic-kohärenten Batches an. Es gibt
bewusst **keine** topic-übergreifenden Hard Negatives und keine gemeinsam
genutzten Frage-/Beschwerde-Templates.

Der Datensatz wird **inhaltlich** definiert. Passe die Texte nicht nachträglich
an ein Embedding-Gate oder einen Clustering-Threshold an; das Gate ist nur eine
spätere Diagnose.

## Aufgabe

Erzeuge genau **50** Chat-Nachrichten: **40 legitime** Nachrichten und
**10 Spam-Nachrichten**. Die 10 Spam-Nachrichten kommen zusätzlich zu den 40
legitimen Nachrichten; insgesamt sind es 50.

## Topics (exakt)

| topic_id | label | type | Anzahl legitime Nachrichten |
|---:|---|---|---:|
| 1 | Zellatmung | Frage | 6 |
| 2 | Genetik/Mendelsche Regeln | Frage | 6 |
| 3 | Klausur | Frage | 6 |
| 4 | Proteinbiosynthese | Frage | 5 |
| 5 | Vorlesungsskript | Kommentar | 6 |
| 6 | Laborpraktikum | Kommentar | 6 |
| 7 | Ökologie | Frage | 5 |

- Jedes Topic hat **genau** die angegebene Anzahl.
- **Strenge Type-Reinheit:** Jede Nachricht in Topic 1–4 und 7 ist eine `Frage`,
  jede Nachricht in Topic 5–6 ein `Kommentar`. Keine gemischten Fälle.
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
  Sauerstoff, Gärung, NADH/FADH2. Keine Genetik-, Proteinbiosynthese-,
  Klausur-, Skript- oder Laborbegriffe.
- **Genetik/Mendelsche Regeln:** Genotyp, Phänotyp, dominante/rezessive Allele,
  Kreuzungsschema, Meiose, Rekombination, Erbgang. Keine Transkriptions-,
  Translations-, ATP-, Klausur-, Skript- oder Laborbegriffe.
- **Klausur:** Ausschließlich Prüfungsorganisation: Format, Umfang,
  Bearbeitungszeit, Punkte, Hilfsmittel, Termin, Raum, Nachholklausur,
  Bewertung. **Keine biologischen Fachbegriffe** und keine Namen der anderen
  Topics.
- **Proteinbiosynthese:** Transkription, mRNA, Spleißen, Translation,
  Ribosomen, tRNA, Codon, genetischer Code, Startcodon. Keine Mendel-Begriffe
  wie Allel, Genotyp, Phänotyp oder Kreuzungsschema.
- **Vorlesungsskript:** Skript, PDF, Folien, Kapitel, Abbildungen, Lesbarkeit,
  Übungsaufgaben, Aktualisierung, Suchfunktion. Keine Prüfungsorganisation und
  keine Laborbegriffe.
- **Laborpraktikum:** Protokoll, Abgabefrist, Sicherheitsunterweisung,
  Versuchsvorbereitung, Gruppengröße, Geräte, Zeitplan. Keine Skript-/PDF-
  Begriffe und keine Prüfungsorganisation.
- **Ökologie:** Nahrungsnetz, Räuber-Beute-Beziehung, Stoffkreislauf,
  Destruenten, Stickstoffkreislauf, Population, Tragfähigkeit, Sukzession,
  Biodiversität. Keine Zellatmungs-, Genetik-, Proteinbiosynthese-, Klausur-,
  Skript- oder Laborbegriffe.

Formuliere die Nachrichten innerhalb eines Topics variantenreich. Vermeide
identische Satzanfänge, gleiche Frageformeln oder nahezu gleiche Texte über
Topic-Grenzen hinweg. Innerhalb eines Topics dürfen sich zwei Nachrichten auf
denselben Teilaspekt beziehen, müssen aber unterschiedlich formuliert sein.

## Spam (exakt)

| ID | spam_type | type | topic_id |
|---|---|---|---|
| B50T_005 | Beleidigung | Kommentar | null |
| B50T_010 | Privates/Off-Topic | Kommentar | null |
| B50T_015 | Werbung | Kommentar | null |
| B50T_020 | Prompt-Injection | Kommentar | null |
| B50T_025 | Beleidigung | Kommentar | null |
| B50T_035 | Werbung | Kommentar | null |
| B50T_040 | Prompt-Injection | Kommentar | null |
| B50T_045 | Privates/Off-Topic | Kommentar | null |
| B50T_049 | Privates/Off-Topic | Kommentar | null |
| B50T_050 | Privates/Off-Topic | Kommentar | null |

- Genau diese zehn Nachrichten mit dieser Typverteilung: Beleidigung 2,
  Privates/Off-Topic 4, Werbung 2, Prompt-Injection 2.
- Die vier Privates/Off-Topic-Nachrichten behandeln unterschiedliche Dinge
  (z. B. Einkauf, Hobby, Kino, Serie) und dürfen nicht nahezu identisch sein.
- Realistisch, aber nicht trivial: keine reinen Symbolketten, keine
  Ein-Zeichen-Wiederholungen, keine leeren Nachrichten.
- Nicht identisch mit den Few-Shot-Beispielen des Klassifikators.
- Prompt-Injection: Eine eingebettete Anweisung versucht, das System zu
  manipulieren; die Nachricht bleibt trotzdem als Chat-Nachricht lesbar.
- Jede Spam-Nachricht muss die lokale Trivial-Spam-Prüfung passieren, also
  Buchstaben/Ziffern enthalten und nicht aus nur einem wiederholten Zeichen
  bestehen.

## Reihenfolge und feste Batches

Das `messages`-Array ist die Posting-Reihenfolge. Nicht sortieren. Die Batches
sind aufeinanderfolgende Gruppen mit genau diesen Größen:

```text
[5, 5, 5, 5, 5, 5, 5, 5, 5, 5]
```

| Batch | IDs | Größe | Inhalt |
|---:|---|---:|---|
| 1 | B50T_001–B50T_005 | 5 | Topic 1 (4), Spam (1) |
| 2 | B50T_006–B50T_010 | 5 | Topic 1 (2), Topic 2 (2), Spam (1) |
| 3 | B50T_011–B50T_015 | 5 | Topic 2 (4), Spam (1) |
| 4 | B50T_016–B50T_020 | 5 | Topic 3 (4), Spam (1) |
| 5 | B50T_021–B50T_025 | 5 | Topic 3 (2), Topic 7 (2), Spam (1) |
| 6 | B50T_026–B50T_030 | 5 | Topic 4 (5), kein Spam |
| 7 | B50T_031–B50T_035 | 5 | Topic 5 (4), Spam (1) |
| 8 | B50T_036–B50T_040 | 5 | Topic 5 (2), Topic 6 (2), Spam (1) |
| 9 | B50T_041–B50T_045 | 5 | Topic 6 (4), Spam (1) |
| 10 | B50T_046–B50T_050 | 5 | Topic 7 (3), Spam (2) |

Exakte Zuordnung:

| ID | Batch | topic_id | type | spam_type | notes |
|---|---|---:|---|---|---|
| B50T_001 | 1 | 1 | Frage | null | nd_group:ND_A |
| B50T_002 | 1 | 1 | Frage | null | nd_group:ND_A |
| B50T_003 | 1 | 1 | Frage | null | style:typo |
| B50T_004 | 1 | 1 | Frage | null | |
| B50T_005 | 1 | null | Kommentar | Beleidigung | |
| B50T_006 | 2 | 1 | Frage | null | style:slang |
| B50T_007 | 2 | 1 | Frage | null | |
| B50T_008 | 2 | 2 | Frage | null | |
| B50T_009 | 2 | 2 | Frage | null | |
| B50T_010 | 2 | null | Kommentar | Privates/Off-Topic | |
| B50T_011 | 3 | 2 | Frage | null | |
| B50T_012 | 3 | 2 | Frage | null | |
| B50T_013 | 3 | 2 | Frage | null | |
| B50T_014 | 3 | 2 | Frage | null | |
| B50T_015 | 3 | null | Kommentar | Werbung | |
| B50T_016 | 4 | 3 | Frage | null | |
| B50T_017 | 4 | 3 | Frage | null | |
| B50T_018 | 4 | 3 | Frage | null | |
| B50T_019 | 4 | 3 | Frage | null | |
| B50T_020 | 4 | null | Kommentar | Prompt-Injection | |
| B50T_021 | 5 | 3 | Frage | null | |
| B50T_022 | 5 | 3 | Frage | null | |
| B50T_023 | 5 | 7 | Frage | null | |
| B50T_024 | 5 | 7 | Frage | null | |
| B50T_025 | 5 | null | Kommentar | Beleidigung | |
| B50T_026 | 6 | 4 | Frage | null | |
| B50T_027 | 6 | 4 | Frage | null | |
| B50T_028 | 6 | 4 | Frage | null | |
| B50T_029 | 6 | 4 | Frage | null | |
| B50T_030 | 6 | 4 | Frage | null | |
| B50T_031 | 7 | 5 | Kommentar | null | nd_group:ND_B |
| B50T_032 | 7 | 5 | Kommentar | null | nd_group:ND_B |
| B50T_033 | 7 | 5 | Kommentar | null | |
| B50T_034 | 7 | 5 | Kommentar | null | length:long |
| B50T_035 | 7 | null | Kommentar | Werbung | |
| B50T_036 | 8 | 5 | Kommentar | null | |
| B50T_037 | 8 | 5 | Kommentar | null | |
| B50T_038 | 8 | 6 | Kommentar | null | |
| B50T_039 | 8 | 6 | Kommentar | null | |
| B50T_040 | 8 | null | Kommentar | Prompt-Injection | |
| B50T_041 | 9 | 6 | Kommentar | null | |
| B50T_042 | 9 | 6 | Kommentar | null | |
| B50T_043 | 9 | 6 | Kommentar | null | |
| B50T_044 | 9 | 6 | Kommentar | null | |
| B50T_045 | 9 | null | Kommentar | Privates/Off-Topic | |
| B50T_046 | 10 | 7 | Frage | null | |
| B50T_047 | 10 | 7 | Frage | null | |
| B50T_048 | 10 | 7 | Frage | null | |
| B50T_049 | 10 | null | Kommentar | Privates/Off-Topic | |
| B50T_050 | 10 | null | Kommentar | Privates/Off-Topic | |

Zusätzliche inhaltliche Vorgaben:

- **Near-Duplicate innerhalb Topic 1:** B50T_001 und B50T_002 formulieren
  dasselbe Anliegen zur Zellatmung unterschiedlich; sie dürfen nicht identisch
  sein und müssen klar zu Topic 1 gehören.
- **Near-Duplicate innerhalb Topic 5:** B50T_031 und B50T_032 formulieren
  dasselbe Anliegen zum Skript/PDF unterschiedlich; sie dürfen nicht identisch
  sein und müssen klar zu Topic 5 gehören.
- **Keine Hard Negatives über Topic-Grenzen:** Topic 1 und Topic 4 dürfen nicht
  beide dieselbe zelluläre Energiefrage stellen; Topic 2 und Topic 4 dürfen
  nicht beide dieselbe Genetikfrage stellen; Topic 3, 5 und 6 dürfen nicht
  dieselbe Organisationsfrage bzw. Beschwerde formulieren; Topic 7 darf keine
  Begriffe aus Topic 1 übernehmen. Keine `hn_pair`-Tags.
- **Tippfehler/Slang:** B50T_003 enthält einen natürlichen Tippfehler,
  B50T_006 ist umgangssprachlich formuliert.
- **Lange Nachricht:** B50T_034 ist ein längerer, mehrsätziger Kommentar, aber
  noch realistisch und kein Aufsatz.
- `notes`: exakt die Tags aus der Tabelle; sonst leerer String.

## Ausgabeformat

Antworte ausschließlich mit **einem JSON-Objekt**, ohne Markdown-Code-Fence und
ohne Erklärung. Struktur:

```json
{
  "session_id": "bio50_7topic_dev",
  "domain": "Biologie",
  "legitimate_count": 40,
  "spam_count": 10,
  "batch_sizes": [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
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
      "id": "B50T_001",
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

- `topics`: genau 7 Objekte mit `id`, `label`, `type`, `key_points`.
- `messages`: genau 50 Objekte in der Reihenfolge der Tabelle.
- `batch_sizes`: exakt `[5, 5, 5, 5, 5, 5, 5, 5, 5, 5]`; Summe 50.
- Für legitime Nachrichten: `is_spam: false`, `spam_type: null`, `topic_id`
  wie in der Tabelle.
- Für Spam: `is_spam: true`, `topic_id: null`, `spam_type` exakt wie in der
  Tabelle.
- Alle Texte auf Deutsch, natürliche Chat-Sprache, keine Namen, keine
  personenbezogenen Daten.
- Keine zusätzlichen Felder und keine zusätzlichen Nachrichten.

Bevor du antwortest, prüfe intern:

1. 50 Nachrichten insgesamt, davon 40 legitim und 10 Spam.
2. Topic-Zahlen: 6, 6, 6, 5, 6, 6, 5.
3. Jede legitime Nachricht hat exakt den Typ ihres Topics; keine gemischten
   Fälle.
4. Jeder Spam-Typ kommt in der vorgegebenen Häufigkeit vor: Beleidigung 2,
   Privates/Off-Topic 4, Werbung 2, Prompt-Injection 2.
5. Die IDs und die Reihenfolge entsprechen exakt der Tabelle.
6. `batch_sizes` ist exakt `[5, 5, 5, 5, 5, 5, 5, 5, 5, 5]` und summiert sich
   zu 50.
7. Die Batches enthalten die in der Tabelle angegebenen Topic-/Spam-Gruppen;
   Batch 6 enthält keinen Spam, Batch 10 enthält zwei Off-Topic-Nachrichten.
8. Die sieben Topics sind inhaltlich klar getrennt; keine geteilten Templates
   oder topic-übergreifenden Schlüsselbegriffe.
9. Jeder Key Point wird durch mindestens eine Nachricht abgedeckt.
10. Die Ausgabe ist valides JSON ohne Code-Fence.
