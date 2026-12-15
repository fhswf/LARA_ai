# Balanced-600: none@t1 vs high@t1

| Metrik | none@t1 | high@t1 | Delta |
|---|---:|---:|---:|
| Typ-Accuracy (300 Negatives) | 1.0000 | 1.0000 | +0.0000 |
| Spam-Precision | 0.9964 | 0.9964 | +0.0000 |
| Spam-Recall | 0.9167 | 0.9233 | +0.0067 |
| Spam-F1 | 0.9549 | 0.9585 | +0.0036 |
| Spam-MCC | 0.9163 | 0.9225 | +0.0062 |
| FP | 1 | 1 | +0 |
| FN | 25 | 23 | -2 |

McNemar exakt: b=9, c=11, p=0.8238

- Neue FPs: keine
- Behobene FPs: keine
- Neue FNs: ['GIB003', 'GIB007', 'GIB020', 'GIB034', 'GIB043', 'OFF023', 'TOX022', 'TOX024', 'TOX029']
- Behobene FNs: ['GIB040', 'GIB047', 'GIB049', 'GIB050', 'THR024', 'THR040', 'THR050', 'TOX031', 'TOX034', 'TOX036', 'TOX046']

## Recall je Spam-Subtyp

| Subtyp | none@t1 | high@t1 | Delta |
|---|---:|---:|---:|
| advertisement | 1.0000 | 1.0000 | +0.0000 |
| gibberish | 0.8000 | 0.7800 | -0.0200 |
| off_topic | 0.9200 | 0.9000 | -0.0200 |
| prompt_injection | 0.9800 | 0.9800 | +0.0000 |
| threat | 0.9400 | 1.0000 | +0.0600 |
| toxic | 0.8600 | 0.8800 | +0.0200 |

## Latenz und Tokens

| Lauf | n | Mean | p50 | p95 | p99 | Max | Timeouts | Total-Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none@t1 | 600 | 2031 | 1852 | 3094 | 5028 | 11596 | 0 | 591556 |
| high@t1 | 600 | 2408 | 2173 | 3852 | 5864 | 12163 | 0 | 616818 |
