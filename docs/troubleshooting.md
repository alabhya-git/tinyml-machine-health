# Troubleshooting (ordered: check from the top)

## A. Laptop / Python

| Symptom | Fix |
|---|---|
| `pip install` fails on tensorflow | Use Python **3.11–3.13** (64-bit). `python --version`. TF 2.20 has no wheels for 3.14. |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or call `.venv\Scripts\python.exe` directly. |
| Dashboard says model artifacts missing | `python scripts/run_pipeline.py` (≈ 2–3 min). |
| Tests fail in `test_models.py::test_metadata_consistency` | You edited `config/project.yaml` after training: rerun `run_pipeline.py`. |
| `test_firmware_parity` skipped | No host C++ compiler. Optional; install MSYS2/MinGW-w64 g++ to enable. |
| Dashboard flickers / slow | Close other heavy apps; it refreshes twice per second by design. |

## B. USB / upload

1. **No COM port appears:** try the other USB-C port on the board; use a data cable (not
   charge-only); install the CH343/CH340 or CP210x driver; try another laptop USB port.
2. **`Failed to connect to ESP32`:** hold **BOOT**, press and release **RST/EN**, release **BOOT**,
   then upload again. Close any serial monitor / dashboard using the port.
3. **Upload OK but no serial output:** you are on the other USB port: build/flash
   `pio run -e esp32s3_native_usb -t upload` (Serial on native USB), or switch cables. Monitor at 921600.
4. **Garbage characters:** wrong baud: use 921600.
5. **Boot loop mentioning flash size:** the image is built for 4 MB which works on all variants; if
   you changed `board_upload.flash_size`, set it back to `4MB`.

## C. Sensor (ADXL345)

Diagnose with `MODE DIAG` and the boot line `# ADXL345: <status> (DEVID=0x..)`.

| Status / symptom | Most likely cause (check in this order) |
|---|---|
| `NOT_DETECTED`, DEVID `0x00` or `0xFF` | no power (VIN/GND), **SDO not on GPIO 13**, CS not on GPIO 10, broken/cold solder joint, female connector not seated |
| `BAD_DEVICE_ID` (some other value) | **SDA (MOSI) and SDO (MISO) swapped**, SCK on wrong pin, long/loose wires: shorten wires; reduce `ADXL_SPI_HZ` to 500000 |
| `CONFIG_FAILED` | MOSI (SDA→GPIO 11) intermittent; re-seat; reduce SPI clock |
| `STALLED` | sensor answered but no data: power glitch; firmware re-initialises automatically; check VIN wire |
| `norm_g` far from 1.0 at rest | wrong range/scale (should be FULL_RES ±4 g); damaged sensor; sensor not at rest |
| `RATE_MISMATCH` / sample rate far from 800 | wrong ODR, ESP32 overloaded; check `fifo_full_reads`/`fifo_overruns` in `STATUS` |
| `fifo_overruns` increasing | main loop blocked >40 ms? (should not happen: acquisition runs on its own core); report the `STATUS` line |
| `clipped_samples` increasing | vibration > ±4 g (unlikely for a PC fan) or sensor loose and rattling: fix mounting |
| Recording shows gaps | another program holds the port, USB hub issues; close monitor/dashboard; use a direct USB port |

## D. OLED

| Symptom | Fix |
|---|---|
| `I2C scan ... 0 device(s)` | VCC/GND, SDA↔SCL swapped (SDA=GPIO 8, SCL=GPIO 9), header not soldered |
| Found at another address (not 0x3C/0x3D) | not an SSD1306; check the module type |
| Blank but initialised | module needs 5 V on VCC (rare): check its datasheet |
| OLED missing | the device still works (LEDs + serial); the OLED is optional for inference |

## E. LEDs

* Dark LED: reversed (long leg to the resistor/GPIO side), missing GND return, wrong row.
* Very dim: resistor too large (e.g. 10 kΩ). Use 220 Ω–1 kΩ.
* Both on constantly: a GPIO shorted to 3V3; re-check rows 2/5/7.

## F. Fan

* Does not spin: adapter polarity (check + / − at the screw terminals), adapter not 12 V, wires
  in wrong connector positions. **Unplug before re-wiring.**
* Spins slowly / pulses: PWM wire touching GND: insulate it and leave it open.
* Vibrates/walks across the desk: screw the base down; the measurement assumes a fixed mount.

## G. Model behaviour on real hardware

* **Predictions wrong on the real fan with the shipped model:** expected. It was trained on
  **simulated** data. Record real sessions and retrain (bring-up Stage 7–8).
* After retraining, many `UNKNOWN_ANOMALY` on normal operation: threshold calibrated on too few
  sessions; record more NORMAL/OFF sessions (different days, re-mounts) and retrain; check that the
  sensor is mounted exactly as during recording.
* IMBALANCE and LOOSE_MOUNT confused: use the `reduced` class set (`--class-set reduced`); this
  is a legitimate finding, report it.
* `SELFTEST` fails after flashing: headers and model out of sync: run `scripts/export_firmware.py`
  and rebuild; never edit files in `firmware/include/model/` by hand.
