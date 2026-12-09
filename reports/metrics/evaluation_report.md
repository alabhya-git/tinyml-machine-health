# Evaluation report - model `2.0.0+machine.5ed62280`

Held-out sessions: {'train': 435, 'val': 147, 'test': 147, 'reserved': 72}  
Windows: {'train': 6090, 'val': 2058, 'test': 2058, 'reserved': 1008}

## Window-level classification (test sessions)

| Model | Accuracy | Macro F1 | Running-state macro F1 | Val accuracy |
|---|---|---|---|---|
| keras_float32 | 0.9436 | 0.9022 | 0.9022 | 0.9286 |
| tflite_float32 | 0.9436 | 0.9022 | 0.9022 | 0.9286 |
| tflite_int8 | 0.9431 | 0.9012 | 0.9012 | 0.9295 |
| int8_reference_engine | 0.9431 | 0.9012 | 0.9012 | 0.9295 |
| baseline_logreg_all_features | 0.9300 | 0.8724 | 0.8724 | 0.9086 |
| baseline_rms_threshold | 0.7133 | 0.4917 | 0.4917 | 0.6948 |

## Deployed INT8 model - per class (test)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| NORMAL | 0.6878 | 0.9286 | 0.7903 | 140 |
| IMBALANCE | 0.9867 | 0.9488 | 0.9674 | 938 |
| MISALIGNMENT | 0.9524 | 0.9398 | 0.9461 | 980 |

Confusion matrix (rows = true, columns = predicted):

```
true\pred           NORMAL    IMBALANCE MISALIGNMENT
NORMAL                 130            0           10
IMBALANCE               12          890           36
MISALIGNMENT            47           12          921

```

## Quantisation

- float32 TFLite: 13184 bytes, INT8 TFLite: 5248 bytes
- INT8 vs float32 argmax agreement (test): 0.9995
- max |p_float - p_int8|: 0.0935; mean: 0.0022
- accuracy change from quantisation: -0.0005

## Session-grouped 5-fold cross-validation (more reliable than the single test split)

- accuracy: **0.9650 +/- 0.0118** (per fold: 0.965, 0.947, 0.958, 0.974, 0.981)
- macro F1: 0.9363 +/- 0.0206; running-state macro F1: 0.9363
- severity MAE: 0.0951 +/- 0.0094
- model: float32 Keras multi-task (same architecture/hyper-parameters)

## Severity regression and health tiers (deployed INT8 model, test recordings)

Severity = fraction of the largest fault size in the training data (imbalance 35 g, horizontal misalignment 2.0 mm, vertical 1.90 mm).

- severity MAE on fault windows: **0.1214** (float32: 0.1210)
- tier accuracy per window (unsmoothed): **0.6662**, within one tier: 0.9645

| condition | true severity | predicted (mean +/- sd) | MAE |
|---|---|---|---|
| IMBALANCE 10g | 0.29 | 0.34 +/- 0.07 | 0.065 |
| IMBALANCE 15g | 0.43 | 0.44 +/- 0.06 | 0.051 |
| IMBALANCE 20g | 0.57 | 0.57 +/- 0.08 | 0.064 |
| IMBALANCE 25g | 0.71 | 0.73 +/- 0.04 | 0.028 |
| IMBALANCE 30g | 0.86 | 0.81 +/- 0.10 | 0.070 |
| IMBALANCE 35g | 1.00 | 0.90 +/- 0.05 | 0.104 |
| IMBALANCE 6g | 0.17 | 0.28 +/- 0.14 | 0.133 |
| MISALIGNMENT 0.51mm | 0.27 | 0.51 +/- 0.16 | 0.251 |
| MISALIGNMENT 0.5mm | 0.25 | 0.39 +/- 0.11 | 0.155 |
| MISALIGNMENT 0.63mm | 0.33 | 0.55 +/- 0.10 | 0.222 |
| MISALIGNMENT 1.0mm | 0.50 | 0.38 +/- 0.15 | 0.148 |
| MISALIGNMENT 1.27mm | 0.67 | 0.73 +/- 0.07 | 0.077 |
| MISALIGNMENT 1.40mm | 0.74 | 0.80 +/- 0.13 | 0.117 |
| MISALIGNMENT 1.5mm | 0.75 | 0.53 +/- 0.16 | 0.231 |
| MISALIGNMENT 1.78mm | 0.94 | 0.76 +/- 0.13 | 0.180 |
| MISALIGNMENT 1.90mm | 1.00 | 0.87 +/- 0.11 | 0.130 |
| MISALIGNMENT 2.0mm | 1.00 | 0.85 +/- 0.10 | 0.148 |

Tier confusion (rows = true tier from the real fault size, columns = predicted):

| | HEALTHY | WATCH | WARNING | CRITICAL |
|---|---|---|---|---|
| HEALTHY | 130 | 6 | 4 | 0 |
| WATCH | 71 | 230 | 233 | 12 |
| WARNING | 27 | 81 | 312 | 56 |
| CRITICAL | 4 | 26 | 167 | 699 |

## Streaming decisions (INT8 + anomaly + smoothing, test sessions)

- session-level majority accuracy: 0.9592
- raw per-window state accuracy: 0.9300
- smoothed final-state accuracy: 0.9368 (window=3, votes=2)

## Anomaly detection (K-means distance)

- threshold: 4.100 (fixed on validation known-condition windows)
- false-positive rate: validation known 0.010, test known 0.014
- ROC-AUC (test known vs reserved): 0.924

| Reserved type (never trained on) | Windows | Sessions | Detection rate | Classifier labelled them as |
|---|---|---|---|---|
| ANOMALY_BEARING | 1008 | 72 | 0.434 | {'NORMAL': 226, 'IMBALANCE': 90, 'MISALIGNMENT': 692} |

Detection of these reserved scenarios does **not** imply detection of all possible motor faults.

## Notes

- Data: MaFaulDa (SMT/UFRJ) real machinery-fault-simulator recordings, underhang triaxial accelerometer resampled 50 kHz -> 3200 Hz (anti-aliased) and quantised like the ADXL345. Results are for that rig; a different machine needs its own data (or the on-device LEARN baseline).
- Splits are by whole recording session; no window of a test session was seen in training.
- Reserved anomaly types were never used for training, scaling, clustering or threshold selection.

Figures: `reports/figures/confusion_int8_test.png`, `severity_int8_test.png`, `anomaly_scores.png`, `training_curves.png`

On-device (ESP32) results from streamed recordings: `reports/metrics/device_eval.md` (scripts/stream_eval.py).
