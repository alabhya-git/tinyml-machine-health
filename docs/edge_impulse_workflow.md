# Edge Impulse workflow (optional, documented, NOT performed)

> **Honesty note:** no Edge Impulse project has been created, trained or exported for this
> repository. The working demo and firmware use the **local** pipeline (TensorFlow → INT8 TFLite →
> TensorFlow Lite Micro). This page lets the team reproduce an equivalent model in Edge Impulse
> if the course requires it.

## When to use which route

| | Local pipeline (default) | Edge Impulse |
|---|---|---|
| Account / internet | none | free EI account |
| Preprocessing | our 28 features, identical in Python and C++ (parity-tested) | EI "Spectral Analysis" block (its own C++ SDK) |
| Classifier | Dense 32-16-C, INT8 | EI "Classification" block, INT8 (EON) |
| Anomaly | K-means distance, our threshold | EI "Anomaly Detection (K-means)" |
| Firmware | `firmware/` (this repo) | EI Arduino library + small sketch |

**Do not mix them.** An EI model expects EI's spectral features; our model expects ours. If you
switch to EI, use the EI library end to end (DSP + model + anomaly) and keep only our sensor
driver, ring buffer, OLED and LED code.

## 1. Export the data in EI format

```powershell
python scripts/export_edge_impulse.py --data data/recorded --class-set four_class
```
Creates `data/edge_impulse/training/` and `testing/` with files `<label>.<session_id>.csv`
(columns `timestamp` (ms), `accX, accY, accZ` (g)). The split is **our session-level split**,
so no window of a test session reaches EI training. Reserved anomalies go to `testing/` as `anomaly`.

## 2. Upload

Install the CLI (Node.js required): `npm install -g edge-impulse-cli`, then
```powershell
edge-impulse-uploader --category training data/edge_impulse/training/*.csv
edge-impulse-uploader --category testing  data/edge_impulse/testing/*.csv
```
(or *Data acquisition → Upload data* in the web UI with "Infer label from filename").

## 3. Impulse design: settings that mirror this project

| Block | Setting |
|---|---|
| Time-series input | window size **1280 ms**, window increase **640 ms**, frequency **800 Hz**, zero-pad off |
| Processing | **Spectral Analysis**: axes accX/accY/accZ; filter: none (or high-pass 2 Hz); analysis type **FFT**, FFT length **1024** (EI may limit FFT length; 512 is acceptable), take log of spectrum: on; overlap FFT frames: on |
| Learning | **Classification**: Dense 32 → Dense 16, 100–300 epochs, learning rate 0.0005–0.001, validation 20 % |
| Anomaly | **Anomaly Detection (K-means)**: 8 clusters, select the RMS / spectral-power features EI marks as most important; set the threshold from known-condition validation data, **not** from the anomaly files |

Then: *Model testing* → run on the `testing` set (includes reserved anomalies); record accuracy,
per-class F1, anomaly detection rate.

## 4. Deploy to the ESP32-S3

*Deployment → Arduino library → Quantized (int8) → EON compiler → Build*. In PlatformIO add the
downloaded zip to `firmware/lib/`, then in a new sketch:

```cpp
#include <your_project_inferencing.h>
// fill a float buffer of EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE values (x,y,z interleaved, in g,
// or m/s^2 if you uploaded m/s^2: units must match training) from our Acquisition ring buffer,
// then:
signal_t signal; numpy::signal_from_buffer(buf, EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE, &signal);
ei_impulse_result_t result; run_classifier(&signal, &result, false);
// result.classification[i].value, result.anomaly
```
Check `EI_CLASSIFIER_FREQUENCY == 800` against `ADXL_ODR_HZ`. Keep `acquisition.*`, `adxl345.*`,
`display.*`, `leds.*` from this repository unchanged.

## 5. What to report if you use EI

The EI project's *Model testing* metrics on **held-out sessions**, the EON RAM/flash estimate
(labelled as an *estimate*), and on-device latency from the ESP32 (measured).
