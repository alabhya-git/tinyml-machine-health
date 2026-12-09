# Product specification (v2): TinyML Machine Health Monitor

## One sentence

A small sensor node (ESP32-S3 + ADXL345) that listens to a rotating machine's vibration and, **on
the microcontroller itself**, tells you *what* is wrong, *how bad* it is, and *whether it has never
seen this problem before*, refreshing every 0.32 s.

## What changed from v1, and why

| v1 (fan prototype) | v2 (this version) |
|---|---|
| Trained only on **simulated** fan vibration | Trained on **real recordings** of a machinery-fault simulator (MaFaulDa, SMT/UFRJ): 801 recordings, 11 000+ windows |
| One cut-off: score > 6.55 → "UNKNOWN ANOMALY", no ranges | **Health 0–100 and four tiers** (HEALTHY / WATCH / WARNING / CRITICAL) driven by a **severity** output |
| Classifier only (which class) | **Multi-task INT8 network**: fault type **and** fault size in one 7 KB model |
| 800 Hz, 1.28 s windows | **3200 Hz** (ADXL345 maximum), 0.64 s windows, decision every 0.32 s |
| Sensor never run | Board assembled and running; all v2 timings below are **measured on the ESP32** |
| Fan needed to test anything | **Hardware-in-the-loop**: held-out recordings are streamed into the ESP32 over USB; the ESP32 runs its complete pipeline on them and is scored against the true labels |
| Fixed threshold for every machine | **On-device learning (`LEARN`)**: the device learns the normal vibration of whatever it is attached to (statistics computed on the chip, stored in flash) |

No fan is used. The team decided not to make further hardware changes; the measured speaker test
(2026-12-08) showed that airborne sound cannot drive the ADXL345 above its own noise floor
(33.6 mg playing vs 33.9 mg silent), so fan audio is not part of the product.

## What the device outputs, every 0.32 s

| Output | Meaning | How it is produced |
|---|---|---|
| **Fault type** | NORMAL / IMBALANCE / MISALIGNMENT + probabilities | INT8 MLP, softmax of the class head |
| **Severity** | fraction of the largest trained fault size (imbalance 35 g, misalignment 2.0 mm); shown also as ≈ g or mm | same INT8 MLP, regression head (multi-task) |
| **Unknown-fault score** | distance to *every* condition seen in training | K-means (64 centroids) in standardised feature space; threshold = 99th percentile of validation windows |
| **Health 0–100 / tier** | 100 × (1 − condition level), EMA-smoothed, tier with hysteresis | level = severity of a known fault, or a score/threshold mapping for an unknown one; an unknown condition is never HEALTHY |
| **Shaft speed** | 1× rotation frequency in Hz and rpm | harmonic-sum peak search 8–70 Hz on the FFT, sub-bin refinement |
| **Reason** | the feature that deviates most (σ) | vs the nearest training centroid, or vs the learned baseline |
| **No vibration** | sensor at rest / machine off | total RMS < 0.06 g (rule, not ML) |

Tier edges on the condition level: HEALTHY < 0.15 ≤ WATCH < 0.40 ≤ WARNING < 0.70 ≤ CRITICAL.
For imbalance this means 6 g → WATCH, 15–20 g → WARNING, 25–35 g → CRITICAL.

OLED: tier + health bar, condition (+ severity %), confidence, rpm, reason. LEDs: green =
HEALTHY, green + red blink = WATCH, red = WARNING, red fast blink = CRITICAL, green fast blink =
learning.

## Operating modes (serial commands)

| Mode | Input | Used for |
|---|---|---|
| `MODE INFER` (boot default) | live ADXL345 at 3200 Hz | stand-alone operation; `LEARN` / `FORGET` |
| `STREAM BEGIN <tag>` + `S,...` lines | recorded vibration sent by the laptop | hardware-in-the-loop evaluation and the main demo |
| `MODE REPLAY` | golden windows stored in flash | demo without a laptop |
| `SELFTEST` | golden vectors | proves on-device DSP + INT8 parity with Python |
| `MODE COLLECT` / `MODE DIAG` / `PINTEST` | raw data / wiring checks | data collection, bring-up |

## What we claim, and what we do not

* We claim: fault-type accuracy, severity error, tier accuracy and unseen-fault detection **on
  held-out recordings of the MaFaulDa rig, computed on the ESP32**; on-device latency and memory.
* We do not claim: that the trained classifier is correct on a different machine (it learned this
  rig). For a new machine the honest tool is `LEARN` (baseline + deviation), or new labelled data.
* MaFaulDa does not document its accelerometer units; we take 1 unit = 1 g. Absolute g values on
  streamed recordings are therefore not comparable with ISO 10816 limits.
* Bearing faults are deliberately **never trained on**. The 3200 Hz sensor cannot see most of
  their signature (it sits above 1.6 kHz), so only part of them is flagged; we report the number.
* Condition monitoring, not remaining-useful-life prediction.

## Demo (what the audience sees)

See [demo_live.md](demo_live.md) for the live runbook. In short:

1. Board boots, `SELFTEST` PASS on the OLED (DSP + INT8 parity on the chip).
2. Dashboard → *ESP32 · machine recordings* → **Play the demo story**: normal → imbalance 6 g →
   15 g → 25 g → 35 g → misalignment 0.5 mm → 2.0 mm → **unseen bearing fault** → normal.
   The OLED and LEDs step through HEALTHY → WATCH → WARNING → CRITICAL; the dashboard shows the
   device's answer next to the ground truth and a live scoreboard.
3. Live sensor: board at rest shows *NO VIBRATION*; put it on something that vibrates (e.g. a
   phone on vibrate), press **LEARN**, wait ~19 s, then change the vibration → tier rises,
   reason shown.
4. Results slide: `reports/metrics/device_eval.md` (on-device, held-out) and
   `reports/metrics/evaluation_report.md` (offline, incl. cross-validation, INT8 vs float).
