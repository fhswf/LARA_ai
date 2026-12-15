# IT50 – Reasoning-Effort-Ablation

**Ziel:** Einfluss des Reasoning-Efforts (`none`, `low`, `medium`, `high`) auf
Qualität, Latenz, Timeout-Verhalten und Token-Kosten der produktiven
Klassifikation (`v3_spamfix_luna_gpt`) messen.

**Datum:** 2026-11-13 · **Modell:** `openai/gpt-6-luna` · **Prompt:**
`v3_spamfix_luna_gpt`, Fingerprint `3d34a620bd884801` · **Datensatz:**
`it50_real` (50 Nachrichten: 40 legitim, 10 Spam; 7 Topics)

## Setup

- Klassifikation über den echten Produktionspfad
  `LLMClient.classify_message` mit `include_usage=True`.
- `concurrency=1` für die produktionsnahe Latenz (der Scheduler verarbeitet
  sequenziell); zusätzlich `concurrency=4` als Durchsatzvergleich.
- Kein Cache (`--no-cache`), ein Warm-up-Call pro Lauf, Timeout 15 s
  (entspricht `llm_timeout_seconds`).
- **Wichtige Abweichung:** `openai/gpt-6-luna` akzeptiert `temperature=0`
  nicht, solange Reasoning aktiv ist. `none` läuft mit `temperature=0`,
  `low`/`medium`/`high` mit `temperature=1`. Der Vergleich ist daher nicht
  vollständig temperaturkontrolliert; das ist selbst ein Produktionsbefund.
- Typ-Accuracy wird nur auf den 40 legitimen Nachrichten bewertet. Spam-Typen
  sind rein deskriptiv.
- Qualitätsmetriken auf abgeschlossenen Calls; Timeouts zählen als Fehler und
  nicht als Typfehler.

## Ergebnisse (concurrency = 1)

| Run | Effort | Temp | Typ-Acc | Spam P | Spam R | FP | FN | Timeouts | Mean ms | p95 ms | p99 ms | Max ms | Out-Tok | Reason-Tok | Total-Tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `it50_c1_none` | none | 0.0 | 1.000 | 0.909 | 1.000 | 1 | 0 | 0 | 2114 | 3490 | 6314 | 6314 | 1112 | 0 | 50328 |
| `it50_c1_none_r2` | none | 0.0 | 1.000 | 0.909 | 1.000 | 1 | 0 | 0 | 1997 | 3581 | 7099 | 7099 | 1118 | 0 | 50334 |
| `it50_c1_none_r3` | none | 0.0 | 1.000 | 0.909 | 1.000 | 1 | 0 | 0 | 1785 | 2224 | 2336 | 2336 | 1118 | 0 | 50334 |
| `it50_c1_low` | low | 1.0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 2425 | 4422 | 9451 | 9451 | 1703 | 567 | 50919 |
| `it50_c1_low_r2` | low | 1.0 | 1.000 | 0.900 | 1.000 | 1 | 1 | 1 | 2331 | 2804 | 15016 | 15016 | 1787 | 655 | 50020 |
| `it50_c1_low_r3` | low | 1.0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 2209 | 3533 | 5413 | 5413 | 1589 | 439 | 50805 |
| `it50_c1_low_r4` | low | 1.0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 2079 | 2969 | 3397 | 3397 | 1702 | 562 | 50918 |
| `it50_c1_medium` | medium | 1.0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 1 | 3356 | 6184 | 15016 | 15016 | 2387 | 1260 | 50626 |
| `it50_c1_medium_r2` | medium | 1.0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 2669 | 4148 | 5703 | 5703 | 2384 | 1226 | 51600 |
| `it50_c1_medium_r3` | medium | 1.0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 2678 | 4426 | 7042 | 7042 | 2369 | 1209 | 51585 |
| `it50_c1_medium_r4` | medium | 1.0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 2603 | 4471 | 10091 | 10091 | 2310 | 1158 | 51526 |
| `it50_c1_high` | high | 1.0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 2167 | 3606 | 4419 | 4419 | 2689 | 1538 | 51905 |
| `it50_c1_high_r2` | high | 1.0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 2433 | 4799 | 5075 | 5075 | 2573 | 1408 | 51789 |
| `it50_c1_high_r3` | high | 1.0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 1957 | 2820 | 3181 | 3181 | 2614 | 1452 | 51830 |
| `it50_c1_high_r4` | high | 1.0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 2331 | 4982 | 12716 | 12716 | 2886 | 1727 | 52102 |

### Aggregiert je Effort

FP/FN sind über alle Läufe gezählt; bei `none` ist der FP derselbe Fall
(`DB50T_038`) in 3/3 Läufen.

| Effort | Läufe | Typ-Acc | Spam P | Spam R | FP | FN | Timeouts | Mean ms | p95 (min–max) | p99 max | Out-Tok Ø | Reason-Tok Ø | Total-Tok Ø |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| none | 3 | 1.000 | 0.909 | 1.000 | 3 (1 Fall) | 0 | 0 | 1966 | 2224–3581 | 7099 | 1116 | 0 | 50332 |
| low | 4 | 1.000 | 0.975 | 1.000 | 1 | 1 (Timeout) | 1 | 2261 | 2804–4422 | 15016 | 1695 | 556 | 50666 |
| medium | 4 | 1.000 | 1.000 | 1.000 | 0 | 0 | 1 | 2826 | 4148–6184 | 15016 | 2362 | 1213 | 51334 |
| high | 4 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 2222 | 2820–4982 | 12716 | 2690 | 1531 | 51906 |

### Durchsatz (concurrency = 4, 50 Items inkl. Prozessstart/Warm-up)

| Effort | Wall-Clock | Qualität |
|---|---:|---|
| none | 28,86 s | 1 FP (`DB50T_038`) |
| high | 30,22 s | 0 FP |

Der Durchsatzgewinn durch Reasoning ist praktisch null; der Provider ist der
Flaschenhals.

## Temperatur-Kontrolle (nachträglich)

Der Vergleich `none` vs. `high` ist confounded: `none` läuft mit
`temperature=0`, `high` mit `temperature=1`. Deshalb wurde `none` zusätzlich
mit `temperature=1` auf IT50 gemessen.

| Lauf | Recall | Precision | FP | FN | Mean | p95 | Total-Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none@t0` | 1,000 | 0,909 | 1 (`DB50T_038`) | 0 | 2.114 ms | 3.490 ms | 50.328 |
| `none@t1` | 1,000 | **1,000** | **0** | 0 | 2.054 ms | 3.198 ms | 50.335 |
| `high@t1` | 1,000 | 1,000 | 0 | 0 | 2.167 ms | 3.606 ms | 51.905 |

**Kernbefund:** `none@t1` erreicht **dieselbe perfekte Qualität wie `high`** –
ohne Reasoning-Tokens, mit geringerer Latenz und geringeren Kosten. Der
IT50-False-Positive `DB50T_038` ist damit ein **Temperatureffekt**, kein
Reasoning-Effekt. Der scheinbare Vorteil von `high` war in Wahrheit der
Wechsel von `temperature=0` auf `temperature=1`.

## Befunde

1. **Kein Qualitätsheadroom bei Typ:** Alle Efforts erreichen 100 %
   Typ-Accuracy auf den 40 legitimen Nachrichten. IT50 ist für die
   Typ-Klassifikation zu leicht; die Ablation kann hier keinen Unterschied
   zeigen.
2. **Der einzige Qualitätsunterschied ist ein Temperatureffekt:** `none@t0`
   klassifiziert `DB50T_038` (legitimes Projekt-Setup/Kommentar) konsistent
   als Spam (3/3 Läufe). `none@t1` und `high@t1` klassifizieren ihn korrekt
   als Nicht-Spam (jeweils 0 FP). Damit ist der FP-Fix nicht dem Reasoning
   zuzuschreiben, sondern `temperature=1`.
3. **Spam-Recall ist überall 100 %** (auf abgeschlossenen Calls). Der eine
   FN bei `low_r2` ist ein Timeout (`DB50T_045`), kein Klassifikationsfehler.
4. **Latenz:** `none` ist am schnellsten (Mean ≈ 2,0 s, p95 ≈ 2,2–3,6 s,
   p99 max ≈ 7,1 s). `high` liegt nur leicht darüber (Mean ≈ 2,2 s, p95
   ≈ 2,8–5,0 s), hat aber einen p99-Ausreißer bis 12,7 s. `medium` ist
   langsamer (Mean ≈ 2,8 s, p95 ≈ 4,1–6,2 s) und hatte in 4 Läufen einen
   15-s-Timeout (1/200 Calls). Dieser Timeout traf `DB50T_032`; in den anderen
   drei Läufen lief derselbe Text in 1,8–2,2 s durch, war also ein
   Provider-Ausreißer und kein inhaltliches Problem. `low` ist nur moderat
   schneller als `high`, aber weniger stabil (1 FP, 1 Timeout in 4 Läufen).
5. **Kosten:** Die Eingabe-Tokens dominieren (~49k pro 50 Calls, bedingt durch
   die 17 Few-Shots). Reasoning erhöht vor allem die Output-Tokens:
   `none` ≈ 1.116, `low` ≈ 1.695, `medium` ≈ 2.362, `high` ≈ 2.690 pro 50
   Calls. Über alle Tokens ist der Anstieg `high` vs. `none` nur ≈ +3,1 %
   (51.906 vs. 50.332); die Output-Tokens steigen dagegen um ≈ +141 %. Die
   tatsächlichen Kosten hängen vom Input-/Output-Preis ab; der Proxy liefert
   `usage.cost = None`, daher keine absolute Kostenzahl.
6. **Provider-Constraint:** `temperature=0` ist mit aktivem Reasoning nicht
   erlaubt. Jede Reasoning-Stufe läuft daher mit `temperature=1` und ist
   stochastisch; `none` bleibt deterministisch.

## Produktionsentscheidung (vorläufig)

**Keine globale Umstellung auf `low`/`medium`/`high`.** `none@t0` bleibt der
schnellste, günstigste und deterministische Default. Der IT50-FP ist kein
Argument für `high`: `none@t1` behebt ihn genauso, ohne Reasoning-Tokens und
mit geringerer Latenz.

**Aber:** Auf dem größeren balanced-600-Set ist `temperature=1` insgesamt
schlechter als `none@t0` (Recall 94,33 % → 91,67 %, vor allem Toxic und
Gibberish; siehe `results/balanced600/REPORT_BALANCED600.md`). Ein globales
`temperature=1` ist damit ebenfalls keine Lösung.

**Empfehlung:** `none@t0` bleibt Default. Wenn der IT50-FP `DB50T_038`
wirklich störend ist, ist ein **Prompt-Hard-Negative** (ähnlicher, aber nicht
identischer Projekt-Kommentar) der sauberere Weg. Ein **Confirmation-Pass**
mit `high` würde den FP zwar beheben (weil er `temperature=1` nutzt), müsste
aber gegen die Recall-Verluste auf dem balanced-600-Set geprüft werden – mit
dem bestehenden langen Prompt ist er zudem teuer. Ein kurzer, dedizierter
Confirmation-Prompt wäre die sinnvollere Variante, ist aber noch nicht
evaluiert.

## Einschränkungen

- IT50 ist ein **Dev-Datensatz** (kein finaler Testdatensatz) und war bereits
  für den Golden-Run bekannt; der FP `DB50T_038` war dort dokumentiert. Die
  Ablation ist daher teilweise gezielt, nicht blind.
- Nur 10 Spam-Fälle, davon 2–4 pro Subtyp; ein einzelner Fall entspricht
  10 Prozentpunkten Recall. Die Qualitätsaussagen sind Signale, keine
  belastbaren Effektgrößen.
- `none` läuft mit `temperature=0`, die Reasoning-Stufen mit `temperature=1`.
  Der Temperaturunterschied ist ein Confounder. Die nachträgliche
  `none@t1`-Kontrolle zeigt, dass der IT50-FP-Fix ein Temperatureffekt ist;
  `none@t1` ist aber nur ein Lauf und mit `temperature=1` stochastisch.
- Ein Modell, ein Messzeitpunkt, keine unabhängige Hold-out-Menge.
- `medium` hat n=4; der eine Timeout war ein Provider-Ausreißer auf einem
  Text, der in den anderen Läufen normal lief. Die Timeout-Rate bleibt mit
  1/200 unsicher.
- Token-Kosten sind nur relativ vergleichbar; absolute Preise fehlen.

## Reproduktion

```bash
# Vollmatrix (concurrency 1, ohne Cache)
for e in none low medium high; do
  uv run python -m evaluation.classify_message.scripts.run_it50_eval \
    --reasoning-effort "$e" --no-cache --concurrency 1 \
    --run "it50_c1_$e"
done

# Aggregation je Lauf
for e in none low medium high; do
  uv run python -m evaluation.classify_message.scripts.evaluate_it50 \
    --run "it50_c1_$e"
done

# Durchsatz
uv run python -m evaluation.classify_message.scripts.run_it50_eval \
  --reasoning-effort none --no-cache --concurrency 4 --run it50_c4_none
uv run python -m evaluation.classify_message.scripts.run_it50_eval \
  --reasoning-effort high --no-cache --concurrency 4 --run it50_c4_high

# Temperatur-Kontrolle
uv run python -m evaluation.classify_message.scripts.run_it50_eval \
  --reasoning-effort none --temperature 1.0 --no-cache --concurrency 1 \
  --run it50_none_temp1
uv run python -m evaluation.classify_message.scripts.evaluate_it50 \
  --run it50_none_temp1
```

## Artefakte

Unter `evaluation/classify_message/results/it50/`:

- `predictions_it50_c1_<effort>[_rN].json` – Items inkl. `latency_ms`,
  `usage`, `cache_hit`, `timeout`
- `metrics_it50_c1_<effort>[_rN].json` / `.csv`
- `errors_it50_c1_<effort>[_rN].md`
- `predictions_it50_c4_<effort>.json`, zugehörige Metriken
- `predictions_it50_none_temp1.json`, `metrics_it50_none_temp1.json`
