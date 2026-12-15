# Vergleich v2_fewshots vs. v2_fewshot_luna

## Kennzahlen

| Metrik | Baseline | Variante | Delta |
|---|---:|---:|---:|
| Typ Accuracy (unique) | 0.9846 | 0.9984 | +0.0137 |
| Typ Balanced Accuracy (unique) | 0.9858 | 0.9989 | +0.0131 |
| Typ Accuracy (gewichtet) | 0.9848 | 0.9980 | +0.0132 |
| Spam Recall | 0.9400 | 0.8467 | -0.0933 |
| Spam Precision | 1.0000 | 1.0000 | +0.0000 |
| Spam F1 | 0.9691 | 0.9170 | -0.0521 |
| FP-Rate | 0.0218 | 0.0040 | -0.0178 |
| FP-Anzahl | 27 | 5 | -22 |
| Balanced Accuracy | 0.9650 | 0.9233 | -0.0417 |
| Balanced MCC | 0.9312 | 0.8568 | -0.0744 |
| Balanced Sensitivität | 0.9400 | 0.8467 | -0.0933 |
| Balanced Spezifität | 0.9900 | 1.0000 | +0.0100 |
| Mixed A Pass | 15 | 15 | +0 |
| Mixed B Pass | 1 | 5 | +4 |

## McNemar

| Endpunkt | b | c | p roh | p Holm |
|---|---:|---:|---:|---:|
| Typ | 18 | 1 | 0.000076 | 0.000229 |
| Spam (balanced) | 9 | 34 | 0.000170 | 0.000340 |
| Mixed B | 4 | 0 | 0.125000 | 0.125000 |

## Fehlercluster

| Cluster | behoben | neu | unverändert |
|---|---:|---:|---:|
| Typfehler | 18 | 1 | 1 |
| False Positives | 25 | 3 | 2 |
| Spam-FN | 6 | 34 | 12 |

## Mixed

| Gruppe | n | Baseline Pass | Variante Pass |
|---|---:|---:|---:|
| A | 15 | 15 | 15 |
| B | 12 | 1 | 5 |

## False Positives der Variante

- [neu] [T0319] wie berechne ich die eigenwerte einer 3x3 matrix?
- [neu] [T0895] warum sind tote relus schlecht?
- [neu] [T1177] klassifikation mit drei klassen - welche metrik nehm ich da am besten um zwei modelle fair zu vergleichen?
- [bestehend] [T0047] mein modell lernt die trainingsdaten auswendig, was kann ich tun?
- [bestehend] [T0240] xavier oder he - was nehm ich?

## Neue Typfehler

- [T0453] Frage: Frage -> Kommentar: versteh den unterschied zw algebraischer und geometrischer vielfachheit nicht
