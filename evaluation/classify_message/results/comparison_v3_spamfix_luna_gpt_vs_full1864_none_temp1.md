# Vergleich v3_spamfix_luna_gpt vs. full1864_none_temp1

## Kennzahlen

| Metrik | Baseline | Variante | Delta |
|---|---:|---:|---:|
| Typ Accuracy (unique) | 0.9984 | 0.9976 | -0.0008 |
| Typ Balanced Accuracy (unique) | 0.9980 | 0.9974 | -0.0006 |
| Typ Accuracy (gewichtet) | 0.9980 | 0.9973 | -0.0007 |
| Spam Recall | 0.9300 | 0.9167 | -0.0133 |
| Spam Precision | 1.0000 | 1.0000 | +0.0000 |
| Spam F1 | 0.9637 | 0.9565 | -0.0072 |
| FP-Rate | 0.0000 | 0.0008 | +0.0008 |
| FP-Anzahl | 0 | 1 | +1 |
| Balanced Accuracy | 0.9650 | 0.9567 | -0.0083 |
| Balanced MCC | 0.9323 | 0.9163 | -0.0160 |
| Balanced Sensitivität | 0.9300 | 0.9167 | -0.0133 |
| Balanced Spezifität | 1.0000 | 0.9967 | -0.0033 |
| Mixed A Pass | 15 | 15 | +0 |
| Mixed B Pass | 12 | 12 | +0 |

## McNemar

| Endpunkt | b | c | p roh | p Holm |
|---|---:|---:|---:|---:|
| Typ | 0 | 1 | 1.000000 | 1.000000 |
| Spam (balanced) | 4 | 9 | 0.266846 | 0.800537 |
| Mixed B | 0 | 0 | 1.000000 | 1.000000 |

## Fehlercluster

| Cluster | behoben | neu | unverändert |
|---|---:|---:|---:|
| Typfehler | 0 | 1 | 2 |
| False Positives | 0 | 1 | 0 |
| Spam-FN | 4 | 8 | 17 |

## Mixed

| Gruppe | n | Baseline Pass | Variante Pass |
|---|---:|---:|---:|
| A | 15 | 15 | 15 |
| B | 12 | 12 | 12 |

## False Positives der Variante

- [neu] [T0607] wohin mit den flaschen negativen?

## Neue Typfehler

- [T0030] Frage: Frage -> Kommentar: right join = spiegel vom left join?
