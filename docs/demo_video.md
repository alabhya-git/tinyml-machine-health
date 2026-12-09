# Demo: script, shot list and narration (v2)

Audience: course evaluators. Length 6–8 min. Everything shown is real output; the numbers to
quote come from `reports/metrics/device_eval.md` (measured on the ESP32) and
`reports/metrics/evaluation_report.md` (offline, incl. cross-validation).

**Honesty rules (say these out loud once):**
* There is no fan. The machine data are **real recordings of a machinery-fault simulator**
  (MaFaulDa, SMT/UFRJ). We stream recordings the model never saw into the ESP32 over USB; the
  ESP32 does all the processing, exactly as for its own sensor.
* The classifier knows *that rig*. On a new machine the honest tool is **LEARN** (on-device
  baseline), not the rig classifier.
* Bearing faults were never trained on; only part of them is flagged (say the number).

## Before recording (10 min)

```powershell
.venv\Scripts\Activate.ps1
python -m pytest -q                       # 106 passed (incl. host-compiled firmware parity)
streamlit run dashboard/app.py            # http://localhost:8501
```
Board on USB (COM12), OLED visible to the camera. Have open: `docs/product_spec.md`,
`reports/metrics/device_eval.md`, `reports/metrics/evaluation_report.md`,
`reports/figures/severity_int8_test.png`, `confusion_int8_test.png`, `anomaly_scores.png`.
A phone that can vibrate (for the live LEARN part).

## Shot list

| # | Screen / camera | What to do | Narration (suggested) |
|---|---|---|---|
| 1 | Title / `product_spec.md` table | – | "A vibration health monitor that runs entirely on an ESP32-S3: it says what is wrong with a rotating machine, how bad it is, and whether it has never seen this problem before." |
| 2 | Camera on the board | Plug in; boot screen | "ESP32-S3, ADXL345 accelerometer sampling at 3200 Hz, OLED, two LEDs. No laptop is needed for inference; the laptop is only a display and a data source." |
| 3 | Dashboard → *Live sensor* → Connect → **Self-test** | OLED shows SELF-TEST PASS 4/4 | "First, proof that the chip computes exactly what we trained: golden windows from Python go through the on-device FFT and the INT8 network. Features agree to 10⁻⁴, severities exactly. This test caught a real bug in the TensorFlow Lite Micro library during development: per-channel quantisation was silently ignored; we now quantise per tensor." |
| 4 | `product_spec.md` pipeline | – | "Every 0.32 s: 0.64 s window, 31 FFT and statistical features, one 5 KB INT8 network with two heads (fault type and fault size), plus a K-means detector for faults it has never seen. That becomes a health score and a tier: HEALTHY, WATCH, WARNING, CRITICAL." |
| 5 | Dashboard → *ESP32 · machine recordings* → Connect → **Play the demo story** (real-time pace) | Camera alternates OLED/LEDs and dashboard | Narrate as it goes: "Healthy machine: HEALTHY 100, green LED, the device even estimates the shaft speed from the vibration (compare with the tachometer on the right). 6 grams of imbalance: WATCH. 15 g: WARNING. 25 and 35 g: CRITICAL, red LED blinking. The severity number tracks the real mass; the dashed blue line is the ground truth." |
| 6 | (same, misalignment) | – | "Now a different fault: shaft misalignment, 0.5 mm then 2 mm. Different type, again graded." |
| 7 | (same, unseen bearing fault) | – | "Finally a bearing fault, which the network has never seen. The classifier must pick a known class, but the unknown-fault score rises over its threshold and the device refuses to call it healthy. Not every bearing window is caught: our sensor stops at 1.6 kHz, where bearing faults mostly live. We report the exact rate." |
| 8 | Scoreboard + `device_eval.md` | – | Quote: on-device fault-type accuracy, tier accuracy (and within one tier), severity error, unseen-fault rate, false alarms, latency ~10 ms per window (3 % of the time budget), device-vs-laptop agreement. "All of these were computed **on the ESP32** for 219 recordings it never saw." |
| 9 | `evaluation_report.md`, severity + confusion figures | – | "Offline: 5-fold cross-validation by recording, 96.5 ± 1.2 % accuracy; INT8 vs float: −0.05 points; a plain vibration-level threshold reaches only 71 %, so the network is doing real work." |
| 10 | Live sensor; phone on vibrate under the board | Click **LEARN**, wait ~19 s (green LED blinks, OLED progress bar) | "For a machine we have no labels for, the device learns its normal on the chip: mean and spread of the 31 features, then calibrates its own threshold. Stored in flash." |
| 11 | (same) change the vibration pattern / lift the phone | Tier rises; *reason* line shows the feature | "Any change from the learned normal raises the tier, and the device tells you which feature moved." |
| 12 | Summary slide | – | "Real data, a real network on a real microcontroller, graded output instead of a single threshold, and every claim measured on the device." |

## Tips

* Real-time pace keeps each recording on screen for 5 s (~15 windows) so the OLED is readable.
* If a tier flickers at a boundary (e.g. 15 g sits between WATCH and WARNING), say so: the
  ground-truth tier itself is near an edge; we report "within one tier" for that reason.
* The *Play ALL held-out* button reproduces the scoreboard live (fast mode, ~18 min).
