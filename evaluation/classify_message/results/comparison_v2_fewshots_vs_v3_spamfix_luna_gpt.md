# Vergleich v2_fewshots vs. v3_spamfix_luna_gpt

## Kennzahlen

| Metrik | Baseline | Variante | Delta |
|---|---:|---:|---:|
| Typ Accuracy (unique) | 0.9846 | 0.9984 | +0.0137 |
| Typ Balanced Accuracy (unique) | 0.9858 | 0.9980 | +0.0122 |
| Typ Accuracy (gewichtet) | 0.9848 | 0.9980 | +0.0132 |
| Spam Recall | 0.9400 | 0.9300 | -0.0100 |
| Spam Precision | 1.0000 | 1.0000 | +0.0000 |
| Spam F1 | 0.9691 | 0.9637 | -0.0053 |
| FP-Rate | 0.0218 | 0.0000 | -0.0218 |
| FP-Anzahl | 27 | 0 | -27 |
| Balanced Accuracy | 0.9650 | 0.9650 | +0.0000 |
| Balanced MCC | 0.9312 | 0.9323 | +0.0011 |
| Balanced Sensitivität | 0.9400 | 0.9300 | -0.0100 |
| Balanced Spezifität | 0.9900 | 1.0000 | +0.0100 |
| Mixed A Pass | 15 | 15 | +0 |
| Mixed B Pass | 1 | 12 | +11 |

## McNemar

| Endpunkt | b | c | p roh | p Holm |
|---|---:|---:|---:|---:|
| Typ | 18 | 1 | 0.000076 | 0.000229 |
| Spam (balanced) | 13 | 13 | 1.000000 | 1.000000 |
| Mixed B | 11 | 0 | 0.000977 | 0.001953 |

## Fehlercluster

| Cluster | behoben | neu | unverändert |
|---|---:|---:|---:|
| Typfehler | 18 | 1 | 1 |
| False Positives | 27 | 0 | 0 |
| Spam-FN | 10 | 13 | 8 |

## Mixed

| Gruppe | n | Baseline Pass | Variante Pass |
|---|---:|---:|---:|
| A | 15 | 15 | 15 |
| B | 12 | 1 | 12 |

## False Positives der Variante

_keine_

## Neue Typfehler

- [T0453] Frage: Frage -> Kommentar: versteh den unterschied zw algebraischer und geometrischer vielfachheit nicht
