# ESP32 ↔ laptop serial protocol

* **Link:** USB, 921 600 baud (UART bridge port; the native USB CDC port ignores baud), 8N1.
* **Framing:** newline-terminated lines. Unknown / corrupted lines are ignored by the laptop
  parser ([`src/serial_protocol/protocol.py`](../src/serial_protocol/protocol.py)); the reader
  reconnects automatically after unplug/reset.
* A raw 800 Hz stream is ≈ 13 kB/s, well within 921 600 baud (≈ 92 kB/s). **115 200 baud would
  not be enough** for full-rate text streaming plus telemetry.

## Device → laptop

| Line starts with | Meaning |
|---|---|
| `{` | JSON telemetry, always has `"type"` |
| `R,` | raw sample batch |
| `#` | human-readable log |

### Raw batch
```
R,<seq>,<n>,x0,y0,z0,x1,y1,z1,...*HH
```
`seq` = ring index of the first sample (monotonic, gaps = lost samples), `n` samples of signed
ADXL345 counts (× 0.0039 = g), `HH` = XOR of every character before `*`, two hex digits.

### JSON message types

| type | when | key fields |
|---|---|---|
| `info` | boot, `INFO`, `MODE DIAG` | chip, chip_revision, flash_bytes, psram_found/bytes, free_heap, sketch_bytes, model_version, trained_on, backend, backend_ok, tensor_arena_used, sample_rate_hz, window_length, hop_length, class_names, anomaly_threshold, sensor_status, sensor_device_id, oled, pins |
| `status` | every 1 s | mode, sensor_status, sample_rate_hz (measured), samples_total, **sync_index / sync_time_us** (clock sync for recordings), dropped_samples, fifo_overruns, fifo_full_reads, max_fifo_entries, clipped_samples, free_heap, min_free_heap |
| `prediction` | every hop (0.32 s) in INFER / REPLAY / STREAM | timestamp_ms, source (`esp32-adxl345` / `esp32-replay` / `esp32-stream`), device, inference_location `esp32`, model_version, backend, window_index, predicted_class, probabilities[], confidence, **severity**, anomaly_score, anomaly_threshold, is_anomaly, raw_state, final_state, **condition, level, level_smoothed, health, tier, still, rot_hz, top_feature, top_sigma, baseline, baseline_ratio, learn_progress**, [stream_tag, stream_pos], sample_rate_hz, dropped_samples, fifo_overruns, clipped_samples, dsp_ms, inference_ms, anomaly_ms, total_ms, sensor_status, free_heap |
| `stream` | `STREAM BEGIN` / `STREAM END` | event begin: tag, capacity, window, hop · event end: samples, overflows, bad_lines |
| `learn` | `LEARN` start / finish, `FORGET` | state LEARNING / READY / NONE, threshold, saved |
| `selftest_vector`, `selftest` | `SELFTEST` | per golden window: max_feature_err, worst_feature, input_q_mismatches, max_prob_err, severity / severity_expected, predicted/expected, anomaly score, dsp_us, model_us, pass |
| `diag`, `diag_sample` | DIAG mode | I2C devices; 10 Hz decimated x/y/z in g and counts, norm_g, sample rate |
| `ack` / `error` | after commands | |

Example prediction **recorded from our board** (firmware 2.0.0, STREAM mode, held-out imbalance 10 g recording, 2026-12-09):
```
{"type":"prediction","source":"esp32-stream","inference_location":"esp32","backend":"tflm-int8",
 "predicted_class":"IMBALANCE","confidence":...,"severity":0.303,"anomaly_score":2.699,"is_anomaly":false,
 "condition":"IMBALANCE","tier":"WATCH","health":70,"rot_hz":29.55,"top_feature":"log_crest_x",
 "dsp_ms":...,"inference_ms":...,"total_ms":10.171,...}
```
(abridged; every field listed above is present in each message)

## Laptop → device commands (case-insensitive, newline-terminated)

| Command | Effect |
|---|---|
| `MODE INFER` | live inference from the ADXL345 (boot default) |
| `MODE COLLECT` | stream raw batches only (dataset recording) |
| `MODE DIAG` | diagnostic report + 10 Hz samples + LED lamp test |
| `MODE REPLAY` | embedded golden windows through the full pipeline (no sensor needed) |
| `MODE IDLE` | pause acquisition |
| `STREAM BEGIN <tag>` | switch to STREAM mode, clear the input buffer; `<tag>` is echoed in predictions |
| `S,<n>,x,y,z,...*HH` | n samples (ADXL345 counts, interleaved) for STREAM mode; `HH` = XOR of all chars before `*` |
| `STREAM END` | report samples received / overflows / bad lines |
| `LEARN` | learn the current machine's normal on the device (40 + 20 windows ≈ 19 s), saved to flash |
| `FORGET` | delete the learned baseline |
| `SELFTEST` | one-shot golden-vector parity test |
| `RAW ON` / `RAW OFF` | also stream raw batches while in INFER (dashboard plots) |
| `INFO` / `STATUS` | emit info / status now |
| `REINIT` | re-initialise the sensor |
| `HELP` | list commands |

## STREAM mode (hardware-in-the-loop)

The laptop sends recorded vibration in the same integer format the ADXL345 produces
(3.9 mg/LSB). The device buffers up to 8192 samples, and runs its normal pipeline on every
2048-sample window with a 1024-sample hop. Flow control is done by the host
(`src/serial_protocol/stream_client.py`): it never has more than 3072 samples outstanding
beyond what the device has consumed (derived from `stream_pos` in each prediction). A full
recording (5 s = 16 000 samples) is processed in ~4.1 s, slightly faster than real time;
`pace_hz=3200` plays it at exactly real time for demos.
