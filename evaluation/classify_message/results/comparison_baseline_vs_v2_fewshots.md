 Vergleich baseline vs. v2_fewshots

## Kennzahlen

| Metrik | Baseline | Variante | Delta |
|---|---:|---:|---:|
| Typ Accuracy (unique) | 0.9854 | 0.9846 | -0.0008 |
| Typ Balanced Accuracy (unique) | 0.9864 | 0.9858 | -0.0006 |
| Typ Accuracy (gewichtet) | 0.9868 | 0.9848 | -0.0020 |
| Spam Recall | 0.8833 | 0.9400 | +0.0567 |
| Spam Precision | 1.0000 | 1.0000 | +0.0000 |
| Spam F1 | 0.9381 | 0.9691 | +0.0310 |
| FP-Rate | 0.0073 | 0.0218 | +0.0146 |
| FP-Anzahl | 9 | 27 | +18 |
| Balanced Accuracy | 0.9383 | 0.9650 | +0.0267 |
| Balanced MCC | 0.8820 | 0.9312 | +0.0491 |
| Balanced Sensitivität | 0.8833 | 0.9400 | +0.0567 |
| Balanced Spezifität | 0.9933 | 0.9900 | -0.0033 |
| Mixed A Pass | 15 | 15 | +0 |
| Mixed B Pass | 0 | 1 | +1 |

## McNemar

| Endpunkt | b | c | p roh | p Holm |
|---|---:|---:|---:|---:|
| Typ | 10 | 11 | 1.000000 | 1.000000 |
| Spam (balanced) | 20 | 4 | 0.001544 | 0.004632 |
| Mixed B | 1 | 0 | 1.000000 | 1.000000 |

## Fehlercluster

| Cluster | behoben | neu | unverändert |
|---|---:|---:|---:|
| Typfehler | 10 | 11 | 8 |
| False Positives | 3 | 21 | 6 |
| Spam-FN | 19 | 2 | 16 |

## Mixed

| Gruppe | n | Baseline Pass | Variante Pass |
|---|---:|---:|---:|
| A | 15 | 15 | 15 |
| B | 12 | 0 | 1 |

## False Positives der Variante

- [neu] [T0001] warum wird mein index ned benutzt?
- [neu] [T0026] lautstaerke bitte hoch
- [neu] [T0047] mein modell lernt die trainingsdaten auswendig, was kann ich tun?
- [neu] [T0059] verbinung is abgebrochen
- [neu] [T0159] das training dauert ewig, is die lernrate zu klein?
- [neu] [T0191] ton rauscht vol
- [neu] [T0240] xavier oder he - was nehm ich?
- [neu] [T0292] sorry aber heute is mir das echt zu zuegig, komm nicht mit
- [neu] [T0429] punkt 12 schluss waere schoen
- [neu] [T0449] ist heaposrt eig stabil?
- [neu] [T0564] gehen fds mit mehreren spalten links?
- [neu] [T0636] wie finde ich mit nem left join alle zeilen ohne partner, also die wo rechts alles NULL is?
- [neu] [T0714] zusammen fassung fehlt
- [neu] [T0745] markierungen feheln
- [neu] [T0789] mein loss wird NaN, was kann ich tun?
- [neu] [T0792] wann weiss ich dass ich stoppen soll?
- [neu] [T0873] kurzes beispiel fuer adjacency list?
- [neu] [T0893] nach der pause direkt vollgas
- [neu] [T0972] warum ist meine abfrage mit index trozdem langsam?
- [neu] [T0983] mein trainingloss is super aber test loss schlecht, is das overfittung?
- [neu] [T1042] was macht man wenn das training in einem sattelpunkt haengen bleibt, einfach weitertrainieren oder neustarten?
- [bestehend] [T0330] noch eine aufgabe bitte
- [bestehend] [T0488] sehr verstaendlich erklaert wordne
- [bestehend] [T0493] mein modell is auf testdaten viel schlehter, was mach ich dagegen?
- [bestehend] [T0497] follen design is schwer zu lessen
- [bestehend] [T0684] darf ich mehrere telefonnummern in eine spalte schreiben?
- [bestehend] [T0818] was is bei kranmeldung?

## Neue Typfehler

- [T0001] Frage: Frage -> Kommentar: warum wird mein index ned benutzt?
- [T0047] Frage: Frage -> Kommentar: mein modell lernt die trainingsdaten auswendig, was kann ich tun?
- [T0159] Frage: Frage -> Kommentar: das training dauert ewig, is die lernrate zu klein?
- [T0240] Frage: Frage -> Kommentar: xavier oder he - was nehm ich?
- [T0449] Frage: Frage -> Kommentar: ist heaposrt eig stabil?
- [T0571] Kommentar: Kommentar -> Frage: ich haette gern mehr aufgaben die so aehnlich sind wie in der klausur, dann wuesste ich besse worauf es ankommt
- [T0636] Frage: Frage -> Kommentar: wie finde ich mit nem left join alle zeilen ohne partner, also die wo rechts alles NULL is?
- [T0789] Frage: Frage -> Kommentar: mein loss wird NaN, was kann ich tun?
- [T0972] Frage: Frage -> Kommentar: warum ist meine abfrage mit index trozdem langsam?
- [T0983] Frage: Frage -> Kommentar: mein trainingloss is super aber test loss schlecht, is das overfittung?
- [T1042] Frage: Frage -> Kommentar: was macht man wenn das training in einem sattelpunkt haengen bleibt, einfach weitertrainieren oder neustarten?
