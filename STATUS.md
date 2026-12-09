# Implementation status

Last updated: 2026-12-09 · model `2.0.0+machine.5ed62280` · firmware 2.0.0

Legend: ✅ done and verified · 🟡 done, partly verified · ➖ not done

## v2 product (see docs/product_spec.md)

| Item | Status | Evidence |
|---|---|---|
| Real training data (MaFaulDa, 801 recordings) | ✅ | `scripts/fetch_mafaulda.py`; `tests/test_stream_and_data.py` (ADXL345 quantisation) |
| 3200 Hz sensing (ADXL345 max ODR, 5 MHz SPI, ±16 g) | ✅ | measured on the board: 3214–3221 Hz, 0 dropped samples, FIFO peak ≤ 8 of 32 entries |
| Multi-task INT8 net (fault type + severity) | ✅ | 5 248 B, FC-only; INT8 vs float −0.05 pt; CV 96.5 ± 1.2 % |
| Unknown-fault detector (K-means 64) | ✅ | ROC-AUC 0.924; on device 43.4 % of unseen bearing windows flagged, 1.4 % false alarms |
| Health 0–100 + 4 tiers, hysteresis | ✅ | `tests/test_health.py`; C++ parity `test_health_tracker_parity`; on device 69.0 % exact / 96.7 % within one tier |
| Shaft-speed (rpm) estimate | ✅ | on device 85.8 % within 5 % of tachometer |
| Hardware-in-the-loop STREAM mode | ✅ | `scripts/stream_eval.py`: 219 recordings streamed, 0 lost lines; device = laptop decisions 100 % |
| On-device `SELFTEST` | ✅ | PASS 4/4 on the board (TFLM). It found the per-channel quantisation bug in the TFLM library, fixed by per-tensor quantisation |
| On-device LEARN / FORGET (baseline in flash) | ✅ | learned on the board (2026-12-09, ~27 s, threshold 4.46 saved); afterwards same input = AS LEARNED/HEALTHY. CHANGED path needs a clearly vibrating object (not demonstrated: our laptop palm rest is at the sensor noise floor) |
| OLED health screen, tier LEDs | 🟡 | running on the board (STREAM + live); appearance to be checked on camera for the video |
| Demo console (dashboard v2) | ✅ | headless test of all three sources; ESP32 mode tested against the board (15 g → WARNING, truth WARNING) |
| Flashing workaround for our board | ✅ | `scripts/flash_esp32.py` + hold BOOT (auto-reset circuit does not reach IO0) |
| Automated tests | ✅ | 106 passed (`python -m pytest -q`), incl. host-compiled firmware parity |

## Measured on our ESP32-S3 (2026-12-09)

* Per window: DSP 9.90 ms, INT8 TFLM 0.31 ms, K-means(64) 0.11 ms, **total 10.3 ms** (p95 10.4 ms).
* TFLM arena used 884 B of 16 KB; free heap 113 KB; static RAM 229 KB (70 %); flash 470 KB (36 %).
* Live sensor at rest: total RMS ≈ 0.035 g → `NO VIBRATION`, tier HEALTHY.

## Experiments that shaped v2 (2026-12-08)

* Speaker → ADXL345 coupling: pure tones only reach the sensor at ~300–1600 Hz (13–19 dB SNR at
  3200 Hz ODR); **real fan recordings (DCASE/MIMII) stay below the sensor noise floor**
  (33.6 mg playing vs 33.9 mg silent) → fan audio is not used.
* Feature check on MaFaulDa: the existing 30 features already separate normal/imbalance (95 %),
  so the DSP was kept and only the shaft-speed feature added.
* Model selection by grouped CV on training recordings: 3 vs 4 classes and stronger
  regularisation were within noise; K-means K=64 beat K=8 (AUC 0.92 vs 0.81).

## Known limitations

* Misalignment severity is the weakest output (MAE up to 0.25 for small misalignments);
  imbalance severity is good (0.03–0.07 for 10–30 g).
* The classifier is specific to the MaFaulDa rig. On another machine use LEARN.
* MaFaulDa accelerometer units are undocumented (taken as g).
* Bearing faults: only 43 % of windows flagged (signature mostly above 1.6 kHz).

## Not done (optional)

➖ Wi-Fi/MQTT alerts · ➖ event log persisted on the device · ➖ fan-audio model (abandoned, see above) ·
➖ 1D-CNN / autoencoder comparison · ➖ Edge Impulse project.
