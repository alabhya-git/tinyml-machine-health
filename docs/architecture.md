# Architecture

## End-to-end pipeline (v2)

```
 input source ──────────────────────────────────────────────────────────────────────────
   A  Live sensor   ADXL345 → SPI 5 MHz → FIFO task (2 ms poll) → ring buffer      [ESP32]
   B  STREAM        held-out MaFaulDa recordings as ADXL345 counts over USB         [ESP32]
                    (scripts/stream_eval.py, dashboard "ESP32 · machine recordings")
   C  Laptop replay same recordings, same INT8 model on the laptop                  [laptop]
                                    │
                 x,y,z in g at 3200 Hz (counts × 0.0039, ±16 g full resolution)
                                    ▼
 window 2048 samples (0.64 s), hop 1024 (0.32 s, 50 % overlap)
                                    ▼
 mean removal ─► time-domain stats ─► periodic Hann ─► rFFT 2048 ─► one-sided |A|² summed over axes
                                    ▼
 31 features (log RMS/P2P/crest/kurtosis ×3, total RMS, dominant f & amp, centroid, entropy,
              2×/3×/½× harmonic ratios, segment irregularity, 9 band fractions to 1.6 kHz,
              shaft speed = harmonic-sum peak 8–70 Hz)
                                    ▼
 standardise (TRAIN mean/std) ─────────────────┬──────────────────────────────┐
                                               ▼                              ▼
          INT8 MLP 31-48-24-(3+1), FULLY_CONNECTED×3          K-means, 64 centroids
          per-tensor quantised (TFLM CMSIS-NN)               score = min ‖z − c_k‖
                                               ▼                              ▼
          softmax(head[0..2]) → fault type                     unknown if score > threshold
          head[3] / 10        → severity 0..1                  (99th pct of validation)
                                               └──────────────┬───────────────┘
                                                              ▼
   level = severity (known fault) | 0 (normal) | max(0.2, (score/thr−1)/2) (unknown)
   [live + LEARNed baseline: level from deviation / learned threshold]
   [total RMS < 0.06 g: NO VIBRATION]
                                                              ▼
   EMA(α=0.5) → health = 100(1−level) → tier with hysteresis 0.05:
   HEALTHY <0.15≤ WATCH <0.40≤ WARNING <0.70≤ CRITICAL
                                                              ▼
   OLED (tier, health bar, condition, severity, rpm, reason) · LEDs · JSON telemetry
```

Measured on the ESP32-S3: 10.3 ms per window (DSP 9.9, INT8 0.31, K-means 0.11).

## Single source of truth

| Artifact | Produced by | Consumed by |
|---|---|---|
| `config/project.yaml` | humans | everything |
| `models/preprocessing.json` (DSP constants, **derived FFT-bin ranges**, feature order, scaler) | `train.py` | laptop inference, `export_firmware.py` |
| `models/anomaly_model.json` (centroids, threshold, rule) | `train.py` | laptop, firmware headers |
| `models/classifier_int8.tflite` / `_float32.tflite` | `quantize.py` | laptop, firmware (`model_data.h`) |
| `models/metadata.json` (classes, version, split session IDs, quantisation params) | `train.py` + `quantize.py` | dashboard, firmware headers, tests |
| `firmware/include/model/*.h` | `export_firmware.py` | firmware (never edited by hand) |

The model version string `1.0.0+<class_set>.<sha256(int8 tflite)[:8]>` is compiled into the
firmware and appears in every telemetry message, so a laptop can always tell which model the
device runs.

## Preprocessing parity (training = laptop = ESP32)

* One **reference implementation** in Python: [`src/dsp/features.py`](../src/dsp/features.py)
  (float64). The C++ port [`firmware/lib/motor_dsp/src/features.cpp`](../firmware/lib/motor_dsp/src/features.cpp)
  follows it step by step in float32.
* No constant is re-derived in C++: band bin ranges, min bin, eps, floors, scaler, centroids,
  quantisation parameters are all generated into `model_params.h`.
* `motor_dsp` is plain C++11 with no Arduino dependency, so `tests/test_firmware_parity.py`
  **compiles the exact firmware sources on the laptop** and compares ~250 real windows
  (all classes + reserved anomalies) against Python:
  max feature error ≈ 2×10⁻⁴ (tolerance 2×10⁻³ + 0.1 %), INT8 inputs within ±1 LSB,
  identical class decisions.
* The same golden windows are embedded in the firmware: `SELFTEST` re-runs them **on the
  ESP32** (DSP parity, model parity vs. host TFLite, end-to-end decision).

## INT8 inference: two equivalent back-ends

| | TFLM (default, `esp32s3` env) | built-in (`esp32s3_builtin` env) |
|---|---|---|
| runtime | TensorFlow Lite Micro (Chirale_TensorFlowLite 2.0.0) running the `.tflite` bytes | ~60 lines of integer C++ (`inference_core.cpp`) using weights extracted from the same `.tflite` |
| ops | `MicroMutableOpResolver<2>`: FULLY_CONNECTED, SOFTMAX | same math |
| requantisation | CMSIS-NN portable kernel, double rounding | gemmlowp double rounding (identical arithmetic) |
| softmax | int8 LUT softmax | float softmax on dequantised int8 logits |

`src/models/int8_reference.py` is the numpy twin of the built-in engine. Tests prove that, with
TFLite's single-rounding mode, it is **bit-exact** with `tf.lite.Interpreter` on the laptop, and
the C++ engine is bit-exact with the numpy engine. The desktop TF 2.20 build uses single rounding,
the ESP32 TFLM/CMSIS-NN build uses double rounding; they differ by ≤ 1 LSB on a few % of inputs
with identical decisions on > 99 % of windows.

## Firmware structure

```
firmware/
  include/app_config.h        ALL pins + tunables (one place)
  include/model/*.h           generated: model params, TFLite bytes, INT8 weights, golden vectors
  lib/motor_dsp/src/          portable: fft, features, scaler/anomaly/int8 engine/smoother, selftest
  src/adxl345.*               register-level SPI driver (mode 3, FULL_RES ±4 g, 800 Hz, FIFO stream)
  src/acquisition.*           FreeRTOS task on core 0: drains FIFO every 5 ms → lock-free ring (4096)
  src/classifier_tflm.*       TFLM backend
  src/display.*  src/leds.*   OLED (fault tolerant) + non-blocking LED patterns
  src/main.cpp                modes, pipeline, telemetry, commands
```

* **Sampling is decoupled from everything else.** The ADXL345's own oscillator is the sample
  clock; its 32-deep FIFO buffers 40 ms; a high-priority task on core 0 drains it every 5 ms into a
  4096-sample ring (5.1 s). `loop()` on core 1 does DSP, inference, OLED (~25 ms/frame) and serial.
* **Bounded memory, no PSRAM:** all buffers static. Link-time static RAM ≈ 99 KB of 320 KB
  (includes Arduino core + Wi-Fi-less runtime); TFLM arena 8 KB. Flash ≈ 423 KB (32 % of the 1.25 MB
  app partition).
* **Measured, not assumed:** effective sample rate (1 s windows), FIFO overruns, FIFO-full polls,
  consumer drops, clipping, per-window DSP / inference / anomaly / total time, free heap.
* **Safety interlocks:** compile-time `static_assert` that sensor ODR == model rate; run-time
  pause of inference when the measured rate deviates > 5 %; sensor health check every second
  with automatic re-initialisation (hot-plug tolerant).

## Leakage controls in training

1. Split whole **sessions** (stratified by label) before windowing.
2. Scaler, network, K-means fitted on train sessions only; early stopping and the anomaly
   threshold use validation sessions; metrics on test sessions.
3. Reserved anomaly sessions never touch training, scaling, clustering or threshold selection.
4. Representative (calibration) data for INT8 = training windows only.
5. Session-grouped 5-fold CV reported alongside the single split.
