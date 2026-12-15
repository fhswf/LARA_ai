# Vergleich v2_fewshot_luna vs. v3_spamfix_luna_gpt

## Kennzahlen

| Metrik | Baseline | Variante | Delta |
|---|---:|---:|---:|
| Typ Accuracy (unique) | 0.9984 | 0.9984 | +0.0000 |
| Typ Balanced Accuracy (unique) | 0.9989 | 0.9980 | -0.0009 |
| Typ Accuracy (gewichtet) | 0.9980 | 0.9980 | +0.0000 |
| Spam Recall | 0.8467 | 0.9300 | +0.0833 |
| Spam Precision | 1.0000 | 1.0000 | +0.0000 |
| Spam F1 | 0.9170 | 0.9637 | +0.0468 |
| FP-Rate | 0.0040 | 0.0000 | -0.0040 |
| FP-Anzahl | 5 | 0 | -5 |
| Balanced Accuracy | 0.9233 | 0.9650 | +0.0417 |
| Balanced MCC | 0.8568 | 0.9323 | +0.0755 |
| Balanced Sensitivität | 0.8467 | 0.9300 | +0.0833 |
| Balanced Spezifität | 1.0000 | 1.0000 | +0.0000 |
| Mixed A Pass | 15 | 15 | +0 |
| Mixed B Pass | 5 | 12 | +7 |

## McNemar

| Endpunkt | b | c | p roh | p Holm |
|---|---:|---:|---:|---:|
| Typ | 1 | 1 | 1.000000 | 1.000000 |
| Spam (balanced) | 29 | 4 | 0.000011 | 0.000033 |
| Mixed B | 7 | 0 | 0.015625 | 0.031250 |

## Fehlercluster

| Cluster | behoben | neu | unverändert |
|---|---:|---:|---:|
| Typfehler | 1 | 1 | 1 |
| False Positives | 5 | 0 | 0 |
| Spam-FN | 29 | 4 | 17 |

## Mixed

| Gruppe | n | Baseline Pass | Variante Pass |
|---|---:|---:|---:|
| A | 15 | 15 | 15 |
| B | 12 | 5 | 12 |

## False Positives der Variante

_keine_

## Neue Typfehler

- [T0241] Kommentar: Kommentar -> Frage: ich hoffe die hausaufgaben sind auch klausurrelevant
