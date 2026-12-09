# Hardware bring-up, data collection, retraining and deployment

Follow the stages **in order**. Each stage has a pass check. Do not continue past a failed
check: go to [troubleshooting.md](troubleshooting.md). Wiring details: [hardware_wiring.md](hardware_wiring.md).

| Stage | What | Needs fan running? |
|---|---|---|
| 0 | Tools and software | no |
| 1 | Soldering headers | no |
| 2 | ESP32 alone: USB, upload, boot, self-test | no |
| 3 | LEDs | no |
| 4 | OLED (I2C) | no |
| 5 | ADXL345 (SPI) diagnostic | no |
| 6 | Sensor on the fan, first live run | **yes** (guarded) |
| 7 | Recording real data | yes |
| 8 | Inspect, retrain, re-deploy | no |
| 9 | Stand-alone demo (no laptop) | yes |

---

## Stage 0: tools and software

* Multimeter (continuity + DC volts), soldering iron, solder, helping hands.
* A **data-capable** USB-C cable (some cables only charge).
* Python environment as in the README (`setup.ps1`).
* PlatformIO: either the **PlatformIO IDE extension for VS Code** (simplest) or the CLI:
  `powershell -ExecutionPolicy Bypass -File setup.ps1 -Firmware` installs it into
  `%USERPROFILE%\.platformio\penv`. Then `pio` = `%USERPROFILE%\.platformio\penv\Scripts\pio.exe`.
* USB-serial driver if Windows does not create a COM port: the 7Semi board's "UART/COM" USB-C port
  normally uses a **WCH CH343/CH340** or **Silicon Labs CP210x** chip. Install the vendor driver.

## Stage 1: soldering headers

Solder the male header strips so the boards can take female Dupont connectors:

* **ESP32-S3 board:** both long header rows. Put the headers into a breadboard first to hold
  them straight, place the board on top, solder one pin at each end, check alignment, then the rest.
* **ADXL345 breakout:** the 9-pin header (GND, VIN, CS, INT1, INT2, SDO, SDA, SCK, 3.3V).
* **OLED:** check whether the 4-pin header is already soldered.

Good joint = shiny, cone-shaped, wetted to both pad and pin. Check for bridges between adjacent
pins with the multimeter (continuity between neighbours = **bad**). Re-flow dull/ball-shaped joints.

## Stage 2: ESP32 alone (nothing else connected)

1. Note the module marking on the metal can (e.g. `ESP32-S3-WROOM-1U-N8R8`). `N8` = 8 MB flash,
   `R8` = 8 MB PSRAM. The firmware works for any variant (configured for 4 MB, no PSRAM) and
   **prints the real flash size and PSRAM** at boot.
2. Plug the USB-C port marked **UART/COM** into the laptop. In *Device Manager → Ports (COM & LPT)*
   a new `COMx` should appear. List ports from Python: `python scripts/collect_serial.py --list`.
3. Build and flash (from the `firmware` folder):
   ```powershell
   cd firmware
   pio run -e esp32s3 -t upload            # add  --upload-port COM5  if several ports exist
   pio device monitor -b 921600            # Ctrl+C to quit
   ```
   **Our board (7Semi ESP32-S3) cannot enter the bootloader automatically** (the USB-UART's RTS
   reaches EN but DTR does not reach IO0, so `pio run -t upload` ends with *"No serial data
   received"*). Use the project flasher instead, and **hold the BOOT button** when it asks:
   ```powershell
   pio run -e esp32s3                                        # build only
   cd ..; python scripts/flash_esp32.py --port COM12 --env esp32s3
   ```
   The script resets the chip every ~2.5 s; the first reset that happens while BOOT is held
   lands in download mode and it flashes immediately. (The OLED keeps its last picture during
   resets, so nothing visible changes. RST/BOOT only affect the ESP32, never the laptop.)
   If you only see output on the other USB-C port (**USB**/native), use `-e esp32s3_native_usb`.
4. **Pass check:** the monitor shows the banner, an `{"type":"info",...}` JSON line with chip,
   flash, PSRAM, `"backend":"tflm-int8","backend_ok":true`, and `# ADXL345: NOT_DETECTED` (expected,
   no sensor yet).
5. Type `SELFTEST` + Enter in the monitor. **Pass check:** `{"type":"selftest","pass":true,...}`.
   This runs the golden windows (exported from Python) through the on-device DSP + TFLM model and
   compares against the laptop results. It proves the model and preprocessing work **on the ESP32**
   before any sensor exists.
6. Type `MODE REPLAY`: predictions with `"source":"esp32-replay"` stream every 0.64 s (embedded
   test windows, clearly labelled replay). `MODE INFER` returns to live mode.
7. Record the numbers for the report: in the self-test lines `dsp_us` / `model_us` are real
   **on-device** timings.

## Stage 3: LEDs

1. **Unplug USB.** Build the LED circuits on the breadboard (wiring page §5–6). Verify resistor values.
2. Connect GPIO 4 → B2, GPIO 5 → I2, and the two returns to GND.
3. Plug in USB. During boot both LEDs alternate (boot pattern). With no sensor, red double-flashes
   (sensor error). Type `MODE DIAG`: lamp test cycles green → red → both.
4. **Pass check:** both LEDs light in the right colours. If one stays dark, flip that LED.

## Stage 4: OLED

1. Unplug USB. Wire VCC→3V3 (A12/C12 node), GND→GND node, SDA→GPIO 8, SCL→GPIO 9.
2. Plug in. **Pass check:** the boot log shows `# I2C scan (SDA=8 SCL=9): 1 device(s) 0x3C` (or 0x3D)
   and `# OLED: SSD1306 initialised`; the display shows *MOTOR MONITOR* and the model version.
3. `MODE DIAG` re-runs the I2C scan (`{"type":"diag","i2c_devices":[...]}`).

## Stage 5: ADXL345 diagnostic (sensor on the desk, fan unplugged)

1. Unplug USB. Wire the sensor exactly as in wiring §3 (VIN→3V3, GND, SCK→12, SDA→11, SDO→13, CS→10).
2. Plug in. **Pass check:** `# ADXL345: OK (DEVID=0xE5, expected 0xE5)`.
3. Type `MODE DIAG`. `diag_sample` lines arrive at 10 Hz:
   * with the board flat, `z_g ≈ ±1.0`, `x_g, y_g ≈ 0`, and **`norm_g ≈ 1.00`** (gravity),
   * tilt it: the 1 g moves between axes,
   * **`sample_rate_hz` ≈ 800** (the ADXL345's own clock; a few % deviation is normal; outside ±5 %
     the firmware pauses inference and reports `RATE_MISMATCH`).
4. Type `STATUS`: check `fifo_overruns` and `dropped_samples` stay **0** while idle.
5. Type `MODE INFER`: predictions now come from the real sensor (`"source":"esp32-adxl345"`).
   With the fan off it should mostly say `OFF`. *The current model was trained on SIMULATED data,
   so any prediction at this stage is only a plumbing test. Real accuracy needs Stage 7–8.*

## Stage 6: sensor on the fan, first live run

1. **Unplug the fan adapter.** Mount the fan on the base with its screws and **both guards**.
2. Fix the sensor rigidly on the fan frame (wiring §8). Route and tie down the wires.
3. Check fan polarity at the adapter's screw terminals with the multimeter (+12 V on the fan's +12 V wire).
4. Laptop: `streamlit run dashboard/app.py` → *ESP32 hardware (serial)* → select port → **Connect**.
   (Close `pio device monitor` first: only one program can open a COM port.)
5. Plug in the fan adapter. Watch: raw waveform, spectrum (a sharp peak at the shaft frequency =
   RPM/60, often harmonics and the blade-pass frequency = blades × RPM/60), predictions from the ESP32.
6. **Pass check:** steady sample rate, `dropped_samples` not increasing, no clipping, plausible spectrum.
   Note the **dominant frequency**: it tells you the fan's real RPM (do not assume a datasheet RPM).

## Stage 7: recording real data

Close the dashboard / serial monitor (port must be free), then for each session:
```powershell
python scripts/collect_serial.py --port COM5 --label NORMAL --duration 30 --mount m1 --notes "guard on, 12V"
```
or `--interactive` to be prompted for several sessions. Files land in
`data/recorded/<LABEL>/<label>_<timestamp>_<mount>.csv` + `.json` metadata (measured sample rate,
gaps, clipping, FIFO overruns, sensor settings).

**What makes the dataset trustworthy**
* ≥ **10 independent sessions per label** (30 s each is plenty). Independent = stop the fan, wait,
  restart it; ideally re-seat the sensor between some sessions (`--mount m1`, `m2`, …) and record on
  more than one day. One long recording cut into pieces is **not** independent.
* Interleave labels (NORMAL, LOOSE, NORMAL, OFF, …) instead of recording all of one label at once.
* One session = one physical condition. Write what you did in `--notes`.

**How to create each condition SAFELY** (power the fan **off** while changing anything):

| Label | How | Safety |
|---|---|---|
| `OFF` | fan unpowered, sensor mounted as usual (try light desk activity in some sessions) | |
| `NORMAL` | fan fully screwed down, guards on | |
| `LOOSE_MOUNT` | loosen **one** fan-to-base screw by 1–2 turns (fan still captured by the other screws); vary which screw between sessions | never remove screws; stop if the fan moves visibly |
| `IMBALANCE` | *optional, only under supervision:* wrap **one** short strip of electrical tape **fully around** one blade near the hub (≈ 0.1–0.3 g, firmly pressed, no loose ends, no metal) | guard on, stand clear, stop immediately if the tape lifts; never add clips, coins or putty |
| reserved anomaly (e.g. `ANOMALY_OTHER`) | a safe condition **never used in training**, e.g. a card blocking part of the intake **outside** the guard, or the base resting on a soft foam pad | nothing ever inside the guard |

If you are not comfortable with the imbalance method, skip it and use the **reduced** class set
(OFF / NORMAL / ABNORMAL = loose mount).

## Stage 8: inspect, retrain, re-deploy

```powershell
python scripts/inspect_dataset.py --data data/recorded          # plots + separability check
# choose class set from the evidence: four_class, or reduced if IMBALANCE ~ LOOSE_MOUNT
python scripts/run_pipeline.py --skip-generate --data data/recorded --class-set reduced
cd firmware; pio run -e esp32s3 -t upload
```
`run_pipeline.py` trains, quantises, evaluates on held-out **sessions**, exports new firmware
headers (model, scaler, centroids, threshold, golden vectors from *your* recordings) and runs tests.
After flashing, run `SELFTEST` again (must pass), then `MODE INFER`.

* Need ≥ 3 sessions per label (train/val/test) as an absolute minimum; 10+ recommended.
* Reserved anomaly sessions: give them a label starting with `ANOMALY_` and add it to
  `classes.reserved_anomaly_labels` in `config/project.yaml`; they are then only used to *evaluate*
  the anomaly detector.
* If 800 Hz proves unreliable: set `signal.sample_rate_hz: 400`, drop the 250–400 Hz band (Nyquist is
  200 Hz) from `features.bands_hz`, set `ADXL_ODR_HZ 400` in `firmware/include/app_config.h`, re-record
  and retrain. The firmware **refuses to compile** if the sensor rate and model rate disagree.

## Stage 9: stand-alone operation (final demo)

Power the ESP32 from any USB power bank / charger (no laptop). It boots into `INFER` mode:
OLED shows state, confidence and anomaly score; LEDs show the condition. The laptop dashboard is
optional and only displays what the ESP32 computed.

Record real on-device performance for the report:
```powershell
python scripts/benchmark.py --device COM5 --firmware
```
