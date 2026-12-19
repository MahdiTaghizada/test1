| run | test macro-F1 | accuracy | ECE raw | ECE calibrated | T | auto-routed | precision of auto-routed |
|---|---|---|---|---|---|---|---|
| baseline | 0.6791 | 0.8165 | 0.0445 | 0.0443 | 1.04 | 60.2% | 0.9220 |
| distilbert | 0.7176 | 0.8363 | 0.0457 | 0.0206 | 1.15 | 68.5% | 0.9330 |
| modernbert | 0.7309 | 0.8359 | 0.0679 | 0.0266 | 1.33 | 69.5% | 0.9283 |

Macro-F1 gain over baseline (target for ModernBERT: >= +3.0 points):

- distilbert: +3.86 points
- modernbert: +5.19 points
