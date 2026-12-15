# PCA vor HAC: Offline-Kalibrierung auf datensatz_A

Stand: 2026-11-02

Status: **abgeschlossen, negatives Ergebnis, keine Produktionsintegration**

## Fragestellung

Kann eine Dimensionsreduktion vor HAC die Clusterqualität verbessern?

Konkret:

> Erreicht PCA-HAC mit wenigen Dimensionen dieselbe oder bessere
> Clusterqualität als HAC auf den vollen 3072 Dimensionen?

Die Kalibrierung lief vollständig offline auf vorhandenen Embeddings und
Ground-Truth-Labels. Es wurden keine LLM- oder Embedding-API-Aufrufe
gemacht.

## Daten und Protokoll

- `datensatz_A`: 2.956 Nachrichten, 100 Sessions, 19 Topics
- Embeddings: `openai/text-embedding-3-large`, 2.956 × 3.072
- Keine Spam-/OOD-Fälle
- PCA pro Typ (`Frage`/`Kommentar`)
- PCA-Fit nur auf Trainings-Sessions
- Äußerer 70/30-Session-Split, stratifiziert über Session-Größen
- 5-Fold-CV mit PCA-Fit pro Fold
- Dimensionen: 8, 16, 32, 64, 128, 256, 512
- Threshold-Sweep: `.15`–`.65`, Schritt `.005`
- Auswahl der Dimension über mittlere CV-Validierungs-ARI, nicht über Test
- Stability: 1.000 Bootstrap-Resamples, 100 Order-Permutationen

## Ergebnisse

### Äußerer Test

| Variante | τ | Test-ARI | Test-F1 | Ø Cluster |
|---|---:|---:|---:|---:|
| HAC 3072-d | 0.245 | **0.695** | **0.759** | 5.13 |
| HAC 3072-d | 0.275 | 0.694 | 0.754 | 6.10 |
| PCA 8-d | 0.1575 | 0.593 | — | — |
| PCA 16-d | 0.1675 | 0.573 | 0.638 | 8.71 |
| PCA 32-d | 0.1550 | 0.572 | — | — |
| PCA 64-d | 0.1600 | 0.549 | — | — |
| PCA 128-d | 0.1525 | 0.493 | — | — |
| PCA 256-d | 0.1550 | 0.463 | — | — |
| PCA 512-d | 0.1525 | 0.458 | — | — |

Die besten PCA-Varianten liegen also ca. **0,10 ARI** unter der
3072-d-Baseline.

### 5-Fold-CV

| Variante | CV-Validierungs-ARI |
|---|---:|
| HAC 3072-d | **0.686** |
| PCA 8-d | 0.587 |
| PCA 16-d | 0.588 |
| PCA 32-d | 0.573 |
| PCA 64-d | 0.536 |
| PCA 128-d | 0.490 |
| PCA 256-d | 0.460 |
| PCA 512-d | 0.448 |

Auch hier ist die Baseline klar besser. Der Effekt ist nicht auf einen
ungünstigen Split beschränkt.

### Erklärte Varianz

| Dimension | Frage | Kommentar |
|---:|---:|---:|
| 8 | 22,3 % | 32,1 % |
| 16 | 33,2 % | 45,5 % |
| 32 | 46,9 % | 60,6 % |
| 64 | 62,8 % | 76,2 % |
| 128 | 78,5 % | 89,7 % |
| 256 | 91,1 % | 98,5 % |
| 512 | 98,4 % | 100,0 % |

Besonders bei Kommentaren bleiben die ersten Dimensionen weit hinter der
vollen Varianz zurück. Das passt zum Ergebnis: Gerade die
Kommentar-Cluster verlieren durch die PCA.

### Stability der gewählten 16-d-Variante

- Mean ARI: `0.571`
- Bootstrap-CI: `[0.506, 0.633]`
- Baseline bei `τ = 0.275`: `0.694`
- Gepaarter Bootstrap: mittlere Differenz `-0.123`
- `P(PCA besser als Baseline) = 0.0`
- Order-Permutationen: Std. `0.0` (HAC bleibt deterministisch)

## Interpretation

Die PCA-Vorstufe verbessert HAC auf `datensatz_A` nicht. Mehrere Faktoren
sprechen dagegen:

1. **Die Embeddings sind bereits semantisch verdichtet.** Die 3072
   Dimensionen sind kein zufälliges Rauschen; PCA entfernt Information,
   die HAC für die Themengrenzen braucht.
2. **Die optimale Schwelle verschiebt sich stark.** Nach PCA liegt der
   beste Threshold bei ca. `0.15`–`0.17` statt `0.245`–`0.275`. Die
   Ähnlichkeitsverteilung wird also deutlich verändert.
3. **Kommentare verlieren besonders.** Bei 16 Dimensionen sind nur ca.
   45 % der Kommentar-Varianz erhalten.
4. **Die Baseline ist über Split und CV konsistent besser.** Das ist kein
   einzelner Ausreißer.
5. **Mehr Dimensionen helfen, aber nicht genug.** Selbst 512 Dimensionen
   erreichen nur ARI `0.458`; die Projektion bleibt schlechter als die
   volle Baseline.

## Thesis-Fazit

> Eine unüberwachte PCA-Vorstufe vor HAC verbessert die Clusterqualität
> auf `datensatz_A` nicht. Die 3072-d-OpenAI-Embeddings enthalten
> relevante semantische Information, die durch die Projektion verloren
> geht. HAC auf den vollen Embeddings mit dem kalibrierten Threshold
> bleibt die bessere Wahl.

Das ist ein sauberes negatives Ergebnis und muss nicht als Fehler
interpretiert werden. Es stützt die Entscheidung, die Embeddings direkt
zu nutzen.

## Grenzen

- Nur `datensatz_A` als Kalibrierungsbasis.
- Keine Per-Session-PCA: Die globale Variante war bereits deutlich
  schlechter; eine instabilere Per-Session-Variante wurde daher nicht
  zusätzlich ausgeführt.
- Keine Auswertung auf bio20/bio50/it50, weil die Kalibrierungsbasis
  bereits eindeutig negativ ist.
- Kein finales Testset berührt.
- Keine Produktionsänderung.

## Artefakte

| Datei | Inhalt |
|---|---|
| `run_pca_calibration.py` | Offline-Kalibrierung |
| `results/outer.json` | äußerer 70/30-Vergleich |
| `results/cv.json` | 5-Fold-CV |
| `results/recommendation.json` | gewählte Dimension, Tau und Stability |
| `README.md` | Kurzfassung und Reproduktion |
| `tests/evaluation/test_pca_hac_calibration.py` | Tests der PCA-Helfer |
