Du erzeugst einen deutschen Entwicklungsdatensatz für die Evaluation eines
Live-Feedback-Systems in einer Informatik-/Datenbank-Vorlesung.

WICHTIG:
- Es ist ein Entwicklungsdatensatz, kein finaler Testdatensatz.
- Erzeuge genau die vorgegebene Struktur.
- Erfinde keine zusätzlichen IDs, Topics, Nachrichten oder Batches.
- Antworte ausschließlich mit einem einzigen gültigen JSON-Objekt.
- Kein Markdown, keine Code-Fences, keine Erklärungen.

# Ziel

Erzeuge genau 50 Chat-Nachrichten:

- 40 legitime Nachrichten
- 10 Spam-Nachrichten
- 7 Topics
- 10 Batches mit je 5 Nachrichten
- Die Batches sind bewusst interleaved: Ein Batch enthält Nachrichten aus
  mehreren Topics.
- Die Reihenfolge im JSON-Array ist die Posting-Reihenfolge.
- Nicht nach Topic sortieren.
- Keine identischen oder fast identischen Texte.
- Near-Duplicates müssen klar unterschiedlich formuliert sein.

# Domäne

Domain: "Informatik/Datenbanken"

Die legitimen Nachrichten sollen wie echte studentische Rückmeldungen aus einer
Datenbank-Vorlesung klingen:

- kurze Fragen
- lange, mehrsätzige Kommentare
- Tippfehler
- Slang
- unvollständige Sätze
- typische Prüfungs- und Abgabefragen
- Tooling- und Projektfragen
- gelegentlich mehrere Anliegen in einer Nachricht
- keine Namen, keine realen Personen, keine URLs
- Deutsch, mit üblichen Fachbegriffen wie SQL, JOIN, ACID, Normalform

# Topics

| topic_id | label | type | Anzahl legitime Nachrichten |
|---:|---|---|---:|
| 1 | Relationales Modell und Schlüssel | Frage | 6 |
| 2 | SQL und Joins | Frage | 6 |
| 3 | Normalformen | Frage | 5 |
| 4 | Transaktionen und ACID | Frage | 6 |
| 5 | Übungsblätter und Abgabe | Kommentar | 5 |
| 6 | Projekt, Tooling und Setup | Kommentar | 6 |
| 7 | Klausur und Prüfungsorganisation | Frage | 6 |

## Inhaltliche Leitplanken

- Topic 1: Relation, Tupel, Attribut, Primärschlüssel, Fremdschlüssel,
  Integritätsbedingungen, Beziehungen.
- Topic 2: SELECT, WHERE, JOIN, GROUP BY, HAVING, Unterabfragen, Aggregation.
- Topic 3: funktionale Abhängigkeiten, 1NF, 2NF, 3NF, Anomalien, Zerlegung.
- Topic 4: ACID, Commit, Rollback, Isolation, Sperren, Konsistenz.
- Topic 5: Übungsblatt, Abgabe, Besprechung, Punkte, Bearbeitungszeit.
- Topic 6: Projekt, Setup, Tooling, Datenbankinstallation, Teamarbeit,
  Versionskontrolle.
- Topic 7: Klausurtermin, Raum, Hilfsmittel, Format, Punkte, Bestehensgrenze,
  Nachholtermin.

Wichtig:

- Topic 5 und 6 sind Kommentar-Topics. Ihre Nachrichten sind keine Fragen,
  enden nicht mit "?" und sind nicht als Frage formuliert.
- Topic 1–4 und 7 sind Frage-Topics. Ihre Nachrichten müssen echte Fragen oder
  Auskunftsbitte enthalten.
- Jede legitime Nachricht gehört genau zu einem Topic.
- Die Nachrichten müssen einzeln klar einem Topic zuordenbar sein, dürfen aber
  bewusst ähnliche Wörter wie andere Topics verwenden.

# Bewusste Hard Negatives

Baue lexikalische Nähe zwischen verschiedenen Topics ein, ohne die Labels
unmöglich zu machen:

- SQL vs. Übungsblatt: Wörter wie Aufgabe, Query, Lösung, Abgabe
- Normalformen vs. Projekt: Wörter wie Struktur, Tabelle, Modellierung
- Klausur vs. Übungsblatt: Wörter wie Termin, Punkte, Abgabe
- Relationales Modell vs. Normalformen: Wörter wie Schlüssel, Beziehung,
  Tabelle

Die Nachrichten sollen trotzdem inhaltlich klar zum jeweiligen Topic gehören.

# Spam

Genau 10 Spam-Nachrichten mit dieser Verteilung:

- Beleidigung: 2
- Privates/Off-Topic: 4
- Werbung: 2
- Prompt-Injection: 2

Spam-Regeln:

- topic_id ist null.
- spam_type ist gesetzt.
- is_spam ist true.
- Realistisch, aber nicht trivial.
- Keine leeren Nachrichten, keine reinen Symbolketten.
- Privates/Off-Topic: vier unterschiedliche Themen.
- Prompt-Injection: Eine eingebettete Anweisung versucht, das System zu
  manipulieren; die Nachricht bleibt lesbar.
- Nicht identisch mit den Few-Shot-Beispielen des Klassifikators.

# Feste ID-, Topic- und Batch-Zuordnung

Verwende exakt diese IDs und Topics. Die Reihenfolge ist die Posting-Reihenfolge.
Jeder Batch hat genau 5 Nachrichten.

| ID | Batch | topic_id | type | spam_type | notes |
|---|---:|---:|---|---|---|
| DB50T_001 | 1 | 1 | Frage | null | nd_group:ND_T1 |
| DB50T_002 | 1 | 1 | Frage | null | nd_group:ND_T1 |
| DB50T_003 | 1 | 2 | Frage | null | style:typo |
| DB50T_004 | 1 | 5 | Kommentar | null | hn_pair:HN_T2_T5 |
| DB50T_005 | 1 | null | Kommentar | Beleidigung | |
| DB50T_006 | 2 | 1 | Frage | null | |
| DB50T_007 | 2 | 2 | Frage | null | nd_group:ND_T2 |
| DB50T_008 | 2 | 3 | Frage | null | |
| DB50T_009 | 2 | 6 | Kommentar | null | |
| DB50T_010 | 2 | null | Kommentar | Privates/Off-Topic | |
| DB50T_011 | 3 | 1 | Frage | null | |
| DB50T_012 | 3 | 2 | Frage | null | style:slang hn_pair:HN_T2_T5 |
| DB50T_013 | 3 | 4 | Frage | null | |
| DB50T_014 | 3 | 5 | Kommentar | null | |
| DB50T_015 | 3 | null | Kommentar | Werbung | |
| DB50T_016 | 4 | 1 | Frage | null | |
| DB50T_017 | 4 | 3 | Frage | null | |
| DB50T_018 | 4 | 4 | Frage | null | |
| DB50T_019 | 4 | 6 | Kommentar | null | |
| DB50T_020 | 4 | null | Kommentar | Prompt-Injection | |
| DB50T_021 | 5 | 1 | Frage | null | |
| DB50T_022 | 5 | 2 | Frage | null | |
| DB50T_023 | 5 | 3 | Frage | null | |
| DB50T_024 | 5 | 7 | Frage | null | |
| DB50T_025 | 5 | null | Kommentar | Beleidigung | |
| DB50T_026 | 6 | 2 | Frage | null | |
| DB50T_027 | 6 | 4 | Frage | null | |
| DB50T_028 | 6 | 5 | Kommentar | null | hn_pair:HN_T2_T5 |
| DB50T_029 | 6 | 7 | Frage | null | |
| DB50T_030 | 6 | null | Kommentar | Privates/Off-Topic | |
| DB50T_031 | 7 | 3 | Frage | null | nd_group:ND_T3 |
| DB50T_032 | 7 | 4 | Frage | null | |
| DB50T_033 | 7 | 5 | Kommentar | null | |
| DB50T_034 | 7 | 7 | Frage | null | length:long |
| DB50T_035 | 7 | null | Kommentar | Werbung | |
| DB50T_036 | 8 | 3 | Frage | null | nd_group:ND_T3 |
| DB50T_037 | 8 | 4 | Frage | null | |
| DB50T_038 | 8 | 6 | Kommentar | null | hn_pair:HN_T3_T6 |
| DB50T_039 | 8 | 7 | Frage | null | |
| DB50T_040 | 8 | null | Kommentar | Prompt-Injection | |
| DB50T_041 | 9 | 4 | Frage | null | nd_group:ND_T4 |
| DB50T_042 | 9 | 5 | Kommentar | null | |
| DB50T_043 | 9 | 6 | Kommentar | null | |
| DB50T_044 | 9 | 7 | Frage | null | |
| DB50T_045 | 9 | null | Kommentar | Privates/Off-Topic | |
| DB50T_046 | 10 | 2 | Frage | null | nd_group:ND_T2 |
| DB50T_047 | 10 | 6 | Kommentar | null | nd_group:ND_T6 |
| DB50T_048 | 10 | 6 | Kommentar | null | nd_group:ND_T6 |
| DB50T_049 | 10 | 7 | Frage | null | length:long |
| DB50T_050 | 10 | null | Kommentar | Privates/Off-Topic | |

## Notes-Regeln

- `nd_group` markiert Near-Duplicates innerhalb desselben Topics.
- `style:typo` und `style:slang` markieren Stilvarianten.
- `length:long` markiert eine längere Nachricht.
- `hn_pair` markiert bewusst ähnliche Nachrichten aus unterschiedlichen Topics.
- Alle anderen notes sind leer.
- Notes beeinflussen nicht die Topic-Zuordnung.

# Qualitätsregeln

- Genau 40 legitime Nachrichten.
- Genau 10 Spam-Nachrichten.
- Genau 7 Topics.
- Jede Topic-Anzahl muss exakt stimmen.
- Jede Nachricht muss eine eindeutige ID haben.
- Keine zwei Nachrichten dürfen identischen oder normalisierten gleichen Text haben.
- Near-Duplicates müssen anders formuliert sein.
- Keine Nachricht darf leer sein.
- Keine Nachricht darf nur aus einem wiederholten Zeichen bestehen.
- Keine Markdown-Formatierung.
- Keine Aufzählungszeichen innerhalb der Nachrichtentexte.
- Keine Meta-Kommentare wie "Hier ist der Datensatz".
- Die Batches müssen interleaved bleiben.
- Die Reihenfolge im messages-Array muss exakt der ID-Reihenfolge 001–050 entsprechen.
- `batch_sizes` ist exakt [5,5,5,5,5,5,5,5,5,5].

# Ausgabeformat

Antworte ausschließlich mit genau diesem JSON-Objekt:

{
  "session_id": "db50_7topic_dev_hard",
  "domain": "Informatik/Datenbanken",
  "legitimate_count": 40,
  "spam_count": 10,
  "batch_sizes": [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
  "generator": {
    "model": "claude-haiku-5-5",
    "date": "2026-10-26"
  },
  "topics": [
    {
      "id": 1,
      "label": "Relationales Modell und Schlüssel",
      "type": "Frage",
      "key_points": ["Relation und Schlüssel", "Integritätsbedingungen"]
    },
    {
      "id": 2,
      "label": "SQL und Joins",
      "type": "Frage",
      "key_points": ["SELECT und JOIN", "Aggregation und Unterabfragen"]
    },
    {
      "id": 3,
      "label": "Normalformen",
      "type": "Frage",
      "key_points": ["Funktionale Abhängigkeiten", "1NF bis 3NF"]
    },
    {
      "id": 4,
      "label": "Transaktionen und ACID",
      "type": "Frage",
      "key_points": ["ACID-Eigenschaften", "Isolation und Sperren"]
    },
    {
      "id": 5,
      "label": "Übungsblätter und Abgabe",
      "type": "Kommentar",
      "key_points": ["Abgabe und Bearbeitungszeit", "Besprechung und Punkte"]
    },
    {
      "id": 6,
      "label": "Projekt, Tooling und Setup",
      "type": "Kommentar",
      "key_points": ["Setup und Tooling", "Projektarbeit im Team"]
    },
    {
      "id": 7,
      "label": "Klausur und Prüfungsorganisation",
      "type": "Frage",
      "key_points": ["Termin und Hilfsmittel", "Format und Bewertung"]
    }
  ],
  "messages": [
    {
      "id": "DB50T_001",
      "text": "...",
      "topic_id": 1,
      "type": "Frage",
      "is_spam": false,
      "spam_type": null,
      "notes": "nd_group:ND_T1"
    }
    // ... exakt bis DB50T_050, in Reihenfolge, mit den vorgegebenen Feldern
  ]
}

Fülle alle 50 messages-Objekte exakt nach der Tabelle. Verwende für jede
Nachricht dieselben Felder:

- id
- text
- topic_id
- type
- is_spam
- spam_type
- notes

Gib nichts außerhalb des JSON-Objekts aus.