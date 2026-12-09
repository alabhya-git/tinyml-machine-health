# On-device (ESP32) evaluation - hardware-in-the-loop

Model `2.0.0+machine.5ed62280` on ESP32-S3 (tflm-int8), firmware 2.0.0.
Every number below was computed **on the ESP32** from streamed recordings it never saw in training.

* recordings: 219  windows: 3066
* class accuracy (known conditions): **0.943**
* severity MAE on fault windows: **0.121** (fraction of the largest fault size)
* tier accuracy: **0.690** (within one tier: 0.967)
* unseen bearing faults flagged UNKNOWN: **0.434**, not HEALTHY: 0.841
* known conditions wrongly flagged UNKNOWN: 0.014
* shaft speed within 5 % of tachometer: 0.858 (median error 0.96 Hz)
* on-device latency per window: total 10.32 ms mean / 10.39 ms p95 (DSP 9.90, INT8 model 0.307, K-means 0.109)

* device vs laptop (same INT8 model): class agreement 1.0000, max severity diff 0.0135, max score diff 0.0001

## Confusion matrix (rows = true, columns = device)

| true \ pred | NORMAL | IMBALANCE | MISALIGNMENT |
|---|---|---|---|
| NORMAL | 130 | 0 | 10 |
| IMBALANCE | 12 | 890 | 36 |
| MISALIGNMENT | 47 | 12 | 921 |

## Severity by fault size

| condition | true | device mean | MAE |
|---|---|---|---|
| IMBALANCE 10g | 0.29 | 0.34 | 0.064 |
| IMBALANCE 15g | 0.43 | 0.44 | 0.051 |
| IMBALANCE 20g | 0.57 | 0.57 | 0.064 |
| IMBALANCE 25g | 0.71 | 0.73 | 0.028 |
| IMBALANCE 30g | 0.86 | 0.81 | 0.069 |
| IMBALANCE 35g | 1.00 | 0.90 | 0.104 |
| IMBALANCE 6g | 0.17 | 0.28 | 0.133 |
| MISALIGNMENT 0.51mm | 0.27 | 0.51 | 0.251 |
| MISALIGNMENT 0.5mm | 0.25 | 0.39 | 0.155 |
| MISALIGNMENT 0.63mm | 0.33 | 0.55 | 0.222 |
| MISALIGNMENT 1.0mm | 0.50 | 0.38 | 0.149 |
| MISALIGNMENT 1.27mm | 0.67 | 0.73 | 0.077 |
| MISALIGNMENT 1.40mm | 0.74 | 0.80 | 0.117 |
| MISALIGNMENT 1.5mm | 0.75 | 0.53 | 0.231 |
| MISALIGNMENT 1.78mm | 0.94 | 0.76 | 0.180 |
| MISALIGNMENT 1.90mm | 1.00 | 0.87 | 0.130 |
| MISALIGNMENT 2.0mm | 1.00 | 0.85 | 0.148 |
