# Latenz und Tokens – full1864_none_temp1

Dedupliziert: 300 Negativ-Predictions werden auch für die 300
überlappenden Typ-Texte verwendet, zählen aber nur einmal.

| Teilmenge | n | Mean | p50 | p95 | p99 | Max | Timeouts | Input-Tok | Output-Tok | Reasoning-Tok | Total-Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kombiniert (unique) | 1564 | 2147 | 1941 | 3346 | 4990 | 11596 | 0 | 1506937 | 34577 | 0 | 1541514 |
| neue 964 Calls | 964 | 2219 | 2036 | 3420 | 4950 | 7842 | 0 | 928525 | 21433 | 0 | 949958 |
| reused 600 | 600 | 2031 | 1852 | 3094 | 5028 | 11596 | 0 | 578412 | 13144 | 0 | 591556 |
