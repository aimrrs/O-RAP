| Metric | Value |
| --- | --- |
| Samples | 36382 |
| Positive samples | 3095 |
| Positive rate (%) | 8.507 |
| Raw PR-AUC | 0.2802 |
| Raw ROC-AUC | 0.8033 |
| Calibrated Brier score | 0.0821 |
| Calibrated log loss | 0.2776 |
| Calibrated precision | 0.1780 |
| Calibrated recall | 0.6446 |
| Calibrated F1 | 0.2790 |

Note: Each held-out satellite fold used its own Platt calibrator. Pooled calibrated Brier score and log loss summarize per-sample probability errors, but calibrated PR-AUC and ROC-AUC are omitted because fold-specific calibration can change score ordering across folds. Raw pooled ranking metrics are reported instead.
