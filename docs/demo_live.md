# Live demo runbook (TA viva, Wed 09 Dec 2026)

Site: **https://alabhya-git.github.io/tinyml-machine-health/** (any laptop, Chrome or Edge, nothing to install)
Code: https://github.com/alabhya-git/tinyml-machine-health · Slot 1: be there 9:45 · Slot 2: 2:15

## 1. Bring
- ESP32 board (sensor + OLED + LEDs already wired) and its **USB data cable** (the one used today)
- A **power bank** + cable (backup: the board runs its built-in demo with no laptop)
- One friend's laptop with **Chrome/Edge** and internet; open the site and the GitHub repo in tabs
- A phone that can vibrate (for LEARN)

## 2. Test at home before leaving (10 min) - do it on the laptop you will actually use
1. Plug the board in. Windows: the port shows as *Silicon Labs CP210x (COMx)*. If no port appears,
   install the CP210x driver (silabs.com, "CP210x VCP drivers") - do this at home, not at the venue.
2. Site → **Connect ESP32 (USB)** → pick the CP210x port → wait 2 s (events box shows *Connected fw 2.0.0*).
3. **Play the demo story** once. **Self-test** once (Live sensor tab → expect *Self-test PASS 4/4*).
4. **LEARN** rehearsal (works on the chip; needs a vibrating phone): Live sensor tab → *Live inference* → put the board flat on
   the phone, start a long vibration (alarm/ringtone on vibrate) → *LEARN normal* → keep it vibrating ~20 s
   (green LED fast-blinks, OLED shows a progress bar) → events say *Baseline READY*. Then stop the vibration
   or change the pattern → tier rises, *why* line shows the feature. If it misbehaves, skip it in the demo.
5. Unplug, plug into the power bank, short-press **BOOT** → OLED cycles the built-in story (tag *D1/9…*).

## 2b. What we measured on the real setup this morning (know this before the TAs ask)
- **It senses vibration, not sound.** The ADXL345 is an accelerometer: it feels motion of whatever it
  touches (like an industrial sensor bolted to a motor). Sound through air does nothing - measured:
  fan audio from a speaker 33.6 mg vs 33.9 mg silence (the sensor's own noise).
- **Board at rest** (desk or laptop palm rest): total vibration ≈ the sensor noise floor (~0.04–0.06 g)
  → *NO VIBRATION → HEALTHY*. The laptop body hardly vibrates; finger drumming next to the board did
  not register either.
- **Board moved / shaken / handled by the wires** → real vibration that looks nothing like the
  machines in training → *UNKNOWN → CRITICAL*. That is the unknown-fault detector doing its job.
- **LEARN works on the chip** (tested 07:2x): it learned in ~27 s, stored threshold 4.46 in flash; the
  same input then read *AS LEARNED → HEALTHY* instead of UNKNOWN/CRITICAL. To show the
  "learned → CHANGED" step you need a clearly vibrating object (phone on vibrate); our laptop is too still.
  The board was reset to "no baseline" afterwards.

## 3. Roles (3 people)
- **A - presenter**: talks, points at the OLED/LEDs.
- **B - driver**: runs the website on the laptop.
- **C - Q&A + backup**: holds the power bank, answers hardware questions, has the repo open.

## 4. The demo (8–10 min) - what to do and what to say

**(1) The problem, 30 s.** "Machines fail with warning signs in their vibration. Our device sits on a
machine and, every 0.32 s, says what is wrong, how bad it is, and whether it is a problem it has never
seen - on a microcontroller, no cloud."

**(2) Hardware, 1 min** (point at the board). ESP32-S3 (dual-core 240 MHz, 512 KB RAM); ADXL345 3-axis
accelerometer on SPI at 5 MHz, sampling **3200 Hz** (its maximum) through its 32-sample FIFO read by a
dedicated FreeRTOS task; SSD1306 OLED on I2C; green/red LEDs. Pins: ADXL SCK 12, SDI 11, SDO 13, CS 10;
OLED SDA 8, SCL 9; LEDs 4 and 5; BOOT button = GPIO0.

**(3) Proof the chip computes what we trained, 30 s.** Live sensor tab → **Self-test** → OLED shows
*PASS 4/4*. "Golden windows from Python go through the chip's own FFT and INT8 network; features agree to
10⁻⁴, outputs exactly. This test caught a real bug: the TensorFlow Lite Micro library ignores per-channel
quantisation; we switched to per-tensor."

**(4) Main demo, 3 min.** Demo tab → **Play the demo story** (real-time pace ticked). B narrates the site,
A points at the OLED/LEDs:
- *Normal* → **HEALTHY 100**, green LED. "It also estimates shaft speed from vibration: 2068 rpm vs
  tachometer 2126 rpm."
- *Imbalance 10 g* → **WATCH**; *20 g* → **WARNING**; *35 g* → **CRITICAL**, red LED blinking. "Severity
  tracks the real added mass (≈ g shown); the dashed line is the ground truth."
- *Misalignment 0.5 mm, 2 mm* → a different fault type, also graded (0.5 mm comes out one tier high).
- *Unseen bearing fault* → **UNKNOWN**: "never in training; the classifier must guess, but the
  unknown-fault score jumps over its threshold, so it refuses to call it healthy."
- Back to *Normal* → HEALTHY. "Every recording here was **held out of training**; the laptop only
  sends raw samples over USB - the ESP32 does every calculation."

**(5) Cases the TAs may ask for, 1–2 min** (Demo tab → pick *Condition* → **Play**):
- **Imbalance 6g** = the detection limit: smallest fault in the dataset, sits on the WATCH edge, often
  called NORMAL. Say it before they find it.
- Another speed of the same fault (second dropdown) - the model is not tied to one rpm.
- Any unseen bearing fault (ball / cage / outer race) - shows the unknown detector, and that not every
  window is caught (43 %).

**(6) Live sensor, 1–2 min** (Live sensor tab → *Live inference*):
- Board lying still → *NO VIBRATION / HEALTHY*. "It only reacts to vibration it feels through contact."
- Pick the board up and shake it gently → *UNKNOWN / CRITICAL*, *why* line names the feature.
  "This vibration is unlike every machine condition it was trained on, so it refuses to call it healthy."
- **LEARN, only if a teammate can make a phone vibrate** (call it, phone on vibrate, board flat on the
  phone): "The classifier only knows the test rig. For a new
machine the device learns *its* normal on the chip: mean and spread of 31 features over 40 windows,
then it calibrates its own threshold on 20 more, stores it in flash." Phone vibrating → LEARN → change
the vibration (lift the board, shake it) → *CHANGED*, tier rises. Before LEARN the phone reads
UNKNOWN/CRITICAL, after LEARN *AS LEARNED/HEALTHY* - that contrast is the point. Long-press BOOT also
starts LEARN. If no phone vibration is available, *say* it: "LEARN is verified on the chip; it needs a
running machine, and our laptop barely vibrates."

**(7) Results, 1 min.** Results tab. Quote:
- On the ESP32, 219 held-out recordings: **94.3 %** fault type, tier **96.7 % within one** (69 % exact),
  severity error 0.12 (imbalance ~0.05), unseen faults **43 %** flagged / 84 % not called healthy,
  1.4 % false alarms, **10.3 ms per decision** (3 % of the time budget), model **5.2 KB**, device and
  laptop decisions 100 % identical.
- Offline: 5-fold cross-validation **96.5 % ± 1.2**; a plain vibration-level threshold only 71 %.

**(8) No laptop at all, 30 s** (C): board on the power bank, short-press **BOOT** → built-in story on
the OLED (the reason line shows *true: IMB 25g* etc.).

## 5. If something goes wrong
| Problem | Do this |
|---|---|
| No port / connect fails | Close other serial programs; replug; **No board** tab = the ESP32's recorded outputs (say so: "recorded, not live") |
| Stream error in events | Stop → Disconnect → replug → Connect → play again |
| Laptop/internet fails | Power bank + BOOT short press (built-in demo) |
| OLED frozen | Unplug/replug the board (OLED keeps its last image during resets) |
| Need to re-flash | `python scripts/flash_esp32.py --port COMx --env esp32s3`, hold BOOT (only on a laptop with the project) |

## 6. Viva questions - short answers

**Why not use the fan?** We decided against further hardware. Instead we used real recordings of an
industrial fault simulator with known fault sizes (MaFaulDa) - better ground truth than anything we
could build. We tested playing fan sounds at the sensor: airborne sound stays below the ADXL345 noise
floor (33.6 vs 33.9 mg), so that route was measured and rejected.

**Is it really running on the ESP32?** Yes. In STREAM mode the laptop sends only ADXL345-format integer
samples; the chip does windowing, FFT, features, INT8 inference, K-means, health. The self-test and the
100 % device = laptop agreement prove the on-chip results equal Python's.

**Why 3200 Hz / 2048-sample window?** Max ADXL345 rate → 1.6 kHz bandwidth for harmonics and band energy;
2048 samples = 0.64 s → 1.56 Hz FFT resolution, fine enough to separate 1×/2× of 12–61 Hz shafts.
50 % overlap → a decision every 0.32 s.

**Features?** 31: per axis log RMS, peak-to-peak, crest factor, kurtosis; total RMS; dominant frequency
and amplitude; spectral centroid, entropy; 2×, 3×, ½× harmonic ratios; RMS irregularity; 9 band-energy
fractions up to 1.6 kHz; shaft speed by harmonic-sum search. Hand-crafted because they are cheap,
explainable and fit 10 ms on the chip.

**Model?** MLP 31-48-24-4, one head: 3 class logits + 10 × severity (multi-task loss: cross-entropy +
weighted MSE). Fully-connected only, full-integer INT8 (5.2 KB), TensorFlow Lite Micro. Softmax and the
severity split are done in C.

**Why a separate anomaly detector?** A classifier always picks a known class. K-means (64 centroids)
measures distance to everything seen in training; threshold = 99th percentile of validation windows.
Chose K=64 by grouped cross-validation (AUC 0.81 → 0.92).

**How do you avoid leakage?** Split by whole recording (not window), stratified by fault and fault size;
scaler, K-means and threshold fitted on training/validation only; bearing faults never used anywhere
before testing; model choices by CV on training recordings only.

**What are the tiers?** level = predicted severity for a known fault, 0 for normal, score/threshold
mapping for unknown (never below WATCH). EMA smoothing, hysteresis. HEALTHY < 0.15 ≤ WATCH < 0.40 ≤
WARNING < 0.70 ≤ CRITICAL. Health = 100 × (1 − level).

**Quantisation effect?** INT8 vs float: −0.05 points accuracy, severity error 0.1214 vs 0.1210;
model 13 KB → 5.2 KB.

**Weaknesses?** Misalignment severity (error up to 0.25); 6 g imbalance near the detection limit; bearing
faults only 43 % flagged (their signature is above our 1.6 kHz bandwidth); classifier is specific to the
rig (that is why LEARN exists); dataset units undocumented (taken as g).

**Memory/compute?** 10.3 ms per window: DSP 9.9 ms, network 0.31 ms, K-means 0.11 ms. TFLM arena
884 B; static RAM 229 KB; flash 858 KB incl. the built-in demo recordings.

**What would you do next?** Record our own labelled machine data; 1D-CNN on the spectrum; wireless alerts.

**Does it work for sound?** No, by design: it is a vibration (accelerometer) monitor. Industrial
condition monitoring puts accelerometers in contact with the machine because vibration carries the
mechanical signature (imbalance at 1× rpm, misalignment at 2×) much more directly than airborne sound.
We measured that playing machine audio at the sensor does not register.

**Why does it say CRITICAL when I shake it?** Shaking is a strong vibration unlike any healthy machine
condition it learned; the unknown-fault score is far above the threshold. A product would be mounted
on a machine and LEARN that machine's normal first.

**How do you know the board is not just printing pre-computed answers?** SELFTEST recomputes golden
windows on the chip; in STREAM mode the laptop sends only raw integer samples (show the Events box /
serial log); the live sensor mode has no laptop data at all; the built-in demo runs on a power bank.

**What does the laptop do?** Only sends samples and draws the device's JSON output. Inference timings in
each message are measured on the ESP32 (micros()).
