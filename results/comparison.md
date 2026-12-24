# Confronto esperimenti

Ordinati per PR-AUC sul test set; soglie scelte sul validation set.

## Dataset: synthetic

| Esperimento | Parametri | Epoca migliore / totali | ROC-AUC train | ROC-AUC test | PR-AUC test | F1 test | S/√B test | Z Asimov test | S | B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| regularized_synthetic | 439169 | 17 / 32 | 0.9885 | 0.9320 | 0.8013 | 0.7601 | 36.25 | 21.29 | 145 | 16 |
| baseline_synthetic | 3457 | 28 / 38 | 0.9709 | 0.9256 | 0.7728 | 0.7115 | 32.26 | 19.68 | 133 | 17 |
| deep_overfit_synthetic | 437761 | 4 / 40 | 1.0000 | 0.9115 | 0.7490 | 0.7316 | 39.80 | 21.67 | 132 | 11 |
