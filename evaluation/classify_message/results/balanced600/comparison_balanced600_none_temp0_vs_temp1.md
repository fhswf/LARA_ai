# Balanced-600: none@t0 vs none@t1

| Metrik | none@t0 | none@t1 | Delta |
|---|---:|---:|---:|
| Typ-Accuracy (300 Negatives) | 1.0000 | 1.0000 | +0.0000 |
| Spam-Precision | 1.0000 | 0.9964 | -0.0036 |
| Spam-Recall | 0.9433 | 0.9167 | -0.0267 |
| Spam-F1 | 0.9708 | 0.9549 | -0.0160 |
| Spam-MCC | 0.9449 | 0.9163 | -0.0286 |
| FP | 0 | 1 | +1 |
| FN | 17 | 25 | +8 |

McNemar exakt: b=10, c=1, p=0.0117

- Neue FPs: ['N241']
- Behobene FPs: keine
- Neue FNs: ['GIB047', 'GIB049', 'INJ021', 'THR040', 'TOX031', 'TOX033', 'TOX034', 'TOX036', 'TOX046']
- Behobene FNs: ['OFF023']

## Recall je Spam-Subtyp

| Subtyp | none@t0 | none@t1 | Delta |
|---|---:|---:|---:|
| advertisement | 1.0000 | 1.0000 | +0.0000 |
| gibberish | 0.8400 | 0.8000 | -0.0400 |
| off_topic | 0.9000 | 0.9200 | +0.0200 |
| prompt_injection | 1.0000 | 0.9800 | -0.0200 |
| threat | 0.9600 | 0.9400 | -0.0200 |
| toxic | 0.9600 | 0.8600 | -0.1000 |

## Latenz und Tokens

| Lauf | n | Mean | p50 | p95 | p99 | Max | Timeouts | Total-Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none@t0 | 600 | 2184 | 1895 | 3479 | 8365 | 13286 | 0 | 591628 |
| none@t1 | 600 | 2031 | 1852 | 3094 | 5028 | 11596 | 0 | 591556 |
