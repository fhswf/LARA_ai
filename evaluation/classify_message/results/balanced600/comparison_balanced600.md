# Balanced-600: none vs high

| Metrik | none | high | Delta |
|---|---:|---:|---:|
| Typ-Accuracy (300 Negatives) | 1.0000 | 1.0000 | +0.0000 |
| Spam-Precision | 1.0000 | 0.9964 | -0.0036 |
| Spam-Recall | 0.9433 | 0.9233 | -0.0200 |
| Spam-F1 | 0.9708 | 0.9585 | -0.0124 |
| Spam-MCC | 0.9449 | 0.9225 | -0.0224 |
| FP | 0 | 1 | +1 |
| FN | 17 | 23 | +6 |

McNemar exakt: b=11, c=4, p=0.1185

- Neue FPs: ['N241']
- Behobene FPs: keine
- Neue FNs: ['GIB003', 'GIB007', 'GIB020', 'GIB034', 'GIB043', 'INJ021', 'TOX022', 'TOX024', 'TOX029', 'TOX033']
- Behobene FNs: ['GIB040', 'GIB050', 'THR024', 'THR050']

## Recall je Spam-Subtyp

| Subtyp | none | high | Delta |
|---|---:|---:|---:|
| advertisement | 1.0000 | 1.0000 | +0.0000 |
| gibberish | 0.8400 | 0.7800 | -0.0600 |
| off_topic | 0.9000 | 0.9000 | +0.0000 |
| prompt_injection | 1.0000 | 0.9800 | -0.0200 |
| threat | 0.9600 | 1.0000 | +0.0400 |
| toxic | 0.9600 | 0.8800 | -0.0800 |

## Latenz und Tokens

| Lauf | n | Mean | p50 | p95 | p99 | Max | Timeouts | Total-Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 600 | 2184 | 1895 | 3479 | 8365 | 13286 | 0 | 591628 |
| high | 600 | 2408 | 2173 | 3852 | 5864 | 12163 | 0 | 616818 |
