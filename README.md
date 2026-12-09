# TinyML Machine Health Monitor on ESP32-S3

**What is wrong with the machine, how bad it is, and is it something never seen before:
decided every 0.32 s on a microcontroller.**
IIIT Delhi · Edge AI / TinyML course project · v2 (2026-12-09)

An ESP32-S3 samples a 3-axis ADXL345 at **3200 Hz**. Every 0.32 s it computes 31 FFT and
statistical features from a 0.64 s window and runs **one 5 KB INT8 multi-task network**
(TensorFlow Lite Micro) that outputs the **fault type** (NORMAL / IMBALANCE / MISALIGNMENT) and
the **fault size** (severity). A **64-centroid K-means detector** scores how unlike every trained
condition the vibration is (unseen faults). Both become a **health score 0–100 and a tier:
HEALTHY / WATCH / WARNING / CRITICAL**, shown on the OLED and LEDs with the shaft speed (rpm,
estimated from the vibration) and the feature that moved most. `LEARN` teaches the device the
normal vibration of any machine **on the chip**.

The models are trained on **real recordings of a machinery-fault simulator** (MaFaulDa,
SMT/COPPE/UFRJ: 801 recordings, 11 214 windows). Without a physical machine we evaluate by
**hardware-in-the-loop**: held-out recordings are streamed over USB into the ESP32, which runs its
complete on-device pipeline on them; the laptop only sends samples and compares the answers with
the dataset's labels. Product definition: [docs/product_spec.md](docs/product_spec.md).

> **Scope, stated plainly**
> * There is no fan in v2. All accuracy numbers are on MaFaulDa recordings **held out of
>   training**; on-device numbers were measured on our board. The classifier knows that rig; for
>   another machine use `LEARN` (baseline) or record labelled data.
> * Bearing faults are never trained on: they test the unknown-fault detector, which flags only
>   part of them (the 3200 Hz sensor cannot see most of their signature above 1.6 kHz).
> * MaFaulDa does not document its accelerometer units (taken as g). Condition monitoring, not
>   remaining-useful-life prediction.

## Results

### Measured on the ESP32 (hardware-in-the-loop, 219 held-out recordings, 3 066 windows)
[reports/metrics/device_eval.md](reports/metrics/device_eval.md), produced by `scripts/stream_eval.py`.

| Metric | ESP32 |
|---|---|
| Fault-type accuracy (normal / imbalance / misalignment) | **94.3 %** |
| Severity MAE on fault windows (fraction of largest fault size) | **0.121**; imbalance 10–30 g: 0.03–0.07 |
| Health tier exact / within one tier | **69.0 % / 96.7 %** |
| Unseen bearing faults flagged UNKNOWN / not reported HEALTHY | **43.4 % / 84.1 %** |
| Known conditions wrongly flagged UNKNOWN | 1.4 % |
| Shaft speed within 5 % of the tachometer | 85.8 % (median error 0.96 Hz) |
| Latency per window: total (DSP / INT8 net / K-means) | **10.3 ms** (9.90 / 0.31 / 0.11), 3 % of the 320 ms budget |
| Device vs laptop on identical windows | 100 % same decisions, severity Δ ≤ 0.014 |
| Memory | INT8 model 5 248 B, TFLM arena 884 B used, static RAM 229 KB, flash 470 KB, heap free 113 KB |
| On-device `SELFTEST` (golden vectors) | PASS 4/4 (features ≤ 6×10⁻⁴, severity exact) |

### Offline (laptop), same held-out split + cross-validation
[reports/metrics/evaluation_report.md](reports/metrics/evaluation_report.md)

| Metric | Value |
|---|---|
| **5-fold CV by recording (network retrained per fold)** | **96.5 % ± 1.2 %** accuracy, severity MAE ≈ 0.095 |
| Test split, INT8 / float32 | 94.31 % / 94.36 %; per recording (majority) 95.9 % |
| Baselines (same features): logistic regression / vibration-level (RMS) threshold | 93.0 % / 71.3 % |
| Unknown-fault ROC-AUC (known test vs unseen bearing) | 0.924 |

Model selection (class scheme, regularisation, K of K-means) was done by grouped CV on the
training recordings only; the test split was not used for any choice.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements.txt
# 1) data, once (~40 min download, 0.4 GB kept; only the needed CSV members are fetched)
python scripts/fetch_mafaulda.py --subsets normal imbalance horizontal-misalignment
python scripts/fetch_mafaulda.py --subsets vertical-misalignment --max-per-group 25
python scripts/fetch_mafaulda.py --subsets underhang overhang --groups "/0g$" --max-per-group 12
# 2) train -> INT8 -> evaluate -> firmware headers -> tests
python scripts/run_pipeline.py --firmware
# 3) flash OUR board (hold BOOT when asked; see docs/hardware_bringup.md)
python scripts/flash_esp32.py --port COM12 --env esp32s3
# 4) on-device evaluation and the demo console
python scripts/stream_eval.py --port COM12
streamlit run dashboard/app.py
```

## What is implemented

| Area | Implementation |
|---|---|
| Data | MaFaulDa fetcher with HTTP range requests (no 13 GB download); anti-aliased 50 kHz → 3200 Hz; quantised exactly like the ADXL345 (3.9 mg/LSB, ±16 g); split by whole recording, stratified by fault **and** fault size; bearing faults reserved |
| DSP (31 features) | per-axis log RMS / P2P / crest / kurtosis, Hann FFT, dominant frequency, centroid, entropy, harmonic ratios, temporal irregularity, 9 band-energy fractions up to 1.6 kHz, **shaft speed** (harmonic-sum peak) |
| Model | multi-task MLP 31-48-24-(3+1): class logits + 10·severity in one FULLY_CONNECTED-only graph; class weights; early stopping |
| Unknown faults | K-means (64 centroids), threshold = 99th percentile of validation windows |
| Health | level = severity (known fault) or score/threshold mapping (unknown, never HEALTHY); EMA + hysteresis tiers; same code in Python and C++ (parity-tested) |
| Quantisation | full-integer INT8, **per-tensor** weights (the ESP32 TFLM CMSIS-NN kernel ignores per-channel scales; found by the on-device self-test) |
| Firmware v2 | ADXL345 at 3200 Hz over 5 MHz SPI, FreeRTOS acquisition task, TFLM INT8 (+ dependency-free INT8 engine), **STREAM mode** (hardware-in-the-loop), **LEARN/FORGET** (on-device baseline, stored in NVS flash), OLED health screen, tier LEDs, JSON telemetry, SELFTEST, DIAG, PINTEST |
| Laptop | Streamlit demo console (ESP32 recordings / live sensor / laptop replay), `stream_eval.py`, `flash_esp32.py` (works around the board's broken auto-reset) |
| Verification | 106 automated tests incl. **host-compiled firmware C++ parity** (features, INT8 head, severity, anomaly, health tiers) |

## Repository structure

```
config/project.yaml        single source of truth (3200 Hz, windows, bands, classes, health tiers, LEARN)
src/data/                  mafaulda.py · remote_zip.py · dataset.py · processed.py · synthetic.py (v1/tests)
src/dsp/features.py        reference feature extractor (the contract the firmware mirrors)
src/models/                classifier.py (multi-task) · tflite_utils.py · int8_reference.py
src/anomaly/kmeans.py      scaler + K-means detector
src/inference/             pipeline.py (laptop inference) · health.py (health/tier contract)
src/serial_protocol/       stream_client.py (STREAM host side) · hil.py (demo player) · reader/protocol
scripts/                   fetch_mafaulda · fetch_dcase_fan · train · quantize · evaluate · export_firmware ·
                           stream_eval · flash_esp32 · run_pipeline · collect_serial · inspect_dataset · ...
models/                    v2 artifacts; legacy_v1_synthetic/ = the old simulated-fan model
firmware/                  PlatformIO project; lib/motor_dsp = portable DSP/INT8/health/self-test
dashboard/app.py           demo console (legacy/ = v1 dashboard)
reports/metrics/           device_eval.md (ESP32) · evaluation_report.md (offline) · figures/
docs/                      product_spec · demo_video · serial_protocol · hardware_bringup · architecture · ...
```

## Documentation

* [docs/product_spec.md](docs/product_spec.md): what the product does, what we claim and don't
* [docs/demo_live.md](docs/demo_live.md): live demo runbook + viva answers · web console: https://alabhya-git.github.io/tinyml-machine-health/
* [docs/serial_protocol.md](docs/serial_protocol.md): telemetry, STREAM wire format, commands
* [docs/hardware_bringup.md](docs/hardware_bringup.md): flashing our board (hold BOOT), bring-up stages
* [docs/architecture.md](docs/architecture.md): pipeline, contracts, parity strategy
* [STATUS.md](STATUS.md): what is done / measured / not done

## Data credit

MaFaulDa - Machinery Fault Database, Signal, Multimedia and Telecommunications Lab (SMT),
COPPE/Poli, Federal University of Rio de Janeiro: https://www02.smt.ufrj.br/~offshore/mfs/page_01.html
(no licence stated on the site; used here for non-commercial academic coursework with credit).
DCASE 2020 Task 2 / MIMII fan recordings (CC BY 4.0) were used only for the speaker-coupling
experiment (`scripts/fetch_dcase_fan.py`).

## Dependencies

Python 3.11–3.13, TensorFlow 2.20 (CPU), scikit-learn, numpy/pandas/scipy, requests, Streamlit +
Plotly, pyserial, pytest. Firmware: PlatformIO `espressif32 @ 6.9.0` (Arduino-ESP32 2.0.17),
Adafruit SSD1306/GFX, Chirale_TensorFlowLite 2.0.0. No cloud services or accounts.
