# Hardware wiring

> **Status:** this wiring is *designed and reviewed*, **not yet validated on the physical
> rig**. Check every connection against this page before applying power.

Pin numbers below are **ESP32-S3 GPIO numbers** (the `GPIOxx`/`IOxx` labels printed next to
the header pins), *not* physical pin positions. All of them are defined in one place:
[`firmware/include/app_config.h`](../firmware/include/app_config.h).

## 1. Safety rules (read first)

1. **Disconnect USB and the 12 V adapter before changing any wire or touching the fan.**
2. The **12 V fan supply never touches the ESP32 or breadboard**: not GPIO, not 3V3, not 5V,
   not the sensor power row. The fan has its own adapter. The ESP32 is powered by USB only.
3. Do not run the fan unless it is **screwed down** and **guarded on both sides** and the guard
   cannot touch the blades. No fingers, wires, tape or tools near the blades while it spins.
4. Never deliberately make anything touch the rotating blades. Never attach loose weights.
5. Route sensor wires away from the blades and tie them down (cable tie / tape) so they
   cannot be pulled into the fan.
6. Everything on the ESP32 side is **3.3 V logic**.

## 2. System overview

```
               USB (power + data)                         12 V adapter (separate!)
 Laptop  <──────────────────────────>  ESP32-S3                  │
                                         │ SPI  ┌───────────┐     │  +12V / GND only
                                         ├──────┤ ADXL345   │     ▼
                                         │      │ (on fan   │   ┌─────────┐
                                         │ I2C  │  housing) │   │ 12 V fan│
                                         ├──────┤ OLED      │   └─────────┘
                                         │ GPIO └───────────┘   PWM + TACH wires unused,
                                         └── green / red LEDs      insulated
```
The fan and the ESP32 share **no** signal wire, so the two supplies do **not** need a
common ground. All ESP32-connected parts (sensor, OLED, LEDs) **must** share the ESP32 GND.

## 3. ADXL345 (EVE breakout) → ESP32-S3, 4-wire SPI

The EVE breakout's pin labels (from its user manual): `GND, VIN, CS, INT1, INT2, SDO, SDA, SCK`
plus a separate `3.3V` pin. In 4-wire SPI mode **`SDA` is the SPI data *input* (MOSI/SDI)** and
**`SDO` is the SPI data *output* (MISO)**. That catches many people out.

| ADXL345 pin | ESP32-S3 | Function | Notes |
|---|---|---|---|
| VIN | **3V3** | power | board has its own regulator + level shifter (accepts 3–5 V); we use 3.3 V |
| GND | **GND** | ground | |
| SCK | **GPIO 12** | SPI clock | |
| SDA | **GPIO 11** | SPI MOSI (data *into* sensor) | |
| SDO | **GPIO 13** | SPI MISO (data *out of* sensor) | |
| CS | **GPIO 10** | chip select (active low) | |
| INT1, INT2 | — | not used | leave unconnected |
| 3.3V | — | not used | leave unconnected |

GPIO 10/11/12/13 are the ESP32-S3's native FSPI pins (CS0/D/CLK/Q), so the hardware SPI
peripheral drives them directly. SPI runs in **mode 3 at 1 MHz** (the ADXL345 allows 5 MHz; we
stay conservative because the breakout's level-shifter slows edges).

## 4. OLED (SSD1306 128×64, 4-pin I2C) → ESP32-S3

| OLED pin | ESP32-S3 | Notes |
|---|---|---|
| VCC | **3V3** | check your module accepts 3.3 V (most 4-pin modules accept 3.3–5 V) |
| GND | **GND** | |
| SDA | **GPIO 8** | I2C data |
| SCL | **GPIO 9** | I2C clock |

The firmware scans the I2C bus at boot and uses address **0x3C** or **0x3D** automatically.
If the OLED is missing or broken, the firmware prints a message and **carries on**.

## 5. LEDs

```
GPIO 4 ──[ 220 Ω … 1 kΩ ]──►|── GND      green   (anode = long leg = side towards the GPIO)
GPIO 5 ──[ 220 Ω … 1 kΩ ]──►|── GND      red
```
* **Long leg = anode (+)** goes towards the resistor/GPIO; **short leg / flat edge = cathode (−)**
  goes to GND. A reversed LED simply stays dark (no damage at these currents).
* Resistor colour codes: 220 Ω = red-red-brown(-gold), 1 kΩ = brown-black-red(-gold).
  **Measure with a multimeter** if unsure. Anything 220 Ω–1 kΩ is fine (≈ 1–6 mA).
* Never connect an LED to a GPIO without a resistor.

LED meaning (non-blocking patterns, see [`firmware/src/leds.h`](../firmware/src/leds.h)):

| Condition | Green | Red |
|---|---|---|
| NORMAL | on | off |
| IMBALANCE / LOOSE MOUNT / ABNORMAL (known fault) | off | on |
| UNKNOWN ANOMALY | off | blinking 4 Hz |
| Fan OFF | off | off |
| Booting | alternating with red, 2 Hz | alternating |
| Sensor error / sample-rate mismatch | off | double flash every 1.2 s |
| COLLECT (recording) | blink 1 Hz | off |
| REPLAY (embedded test windows) | slow blink together | slow blink together |
| DIAG lamp test | green 1 s → red 1 s → both 1 s | |

## 6. Breadboard layout (proposed; continuity not yet verified)

Our numbering: rows counted from the LED end; columns **A–E** (left half) and **F–J** (right half).
On a standard breadboard the 5 holes **A–E of one row are connected**, the 5 holes **F–J of one
row are connected**, and the two halves are **isolated** by the centre channel. **Verify this with
a multimeter in continuity mode before use.** Some boards also split the power rails in the middle.

```
 row   A    B    C    D    E   |   F    G    H    I    J
  2   [Rg] [Sg]  .    .    .   |   .    .    .   [Sr] [Rr]     Rg/Rr = resistor ends
  5   [Rg]  .   [G+]  .    .   |   .    .   [R+]  .   [Rr]     G+/R+ = LED anode (long leg)
  7    .   [Ng] [G-]  .    .   |   .    .   [R-] [Nr]  .       G-/R- = LED cathode (short leg)
 12  [3V3][VIN][VCC]  .    .   | [GND][GND][GND]  .    .       power distribution
 16  [12]   .    .    .  [SCK] |                                SPI clock
 17  [11]   .    .    .  [SDA] |                                SPI MOSI
 18  [13]   .    .    .  [SDO] |                                SPI MISO
 19  [10]   .    .    .  [CS]  |                                SPI chip select
 22  [ 8]   .    .    .  [SDA] |                                OLED SDA
 23  [ 9]   .    .    .  [SCL] |                                OLED SCL
```

| Component | Hole 1 | Hole 2 |
|---|---|---|
| Green LED | C5 (long leg) | C7 (short leg) |
| Green resistor | A2 | A5 |
| Red LED | H5 (long leg) | H7 (short leg) |
| Red resistor | J2 | J5 |
| Green signal wire | B2 | ESP32 GPIO 4 |
| Red signal wire | I2 | ESP32 GPIO 5 |
| Green LED return | B7 | common GND |
| Red LED return | I7 | common GND |
| ESP32 3V3 | A12 | |
| ADXL345 VIN | B12 | |
| OLED VCC | C12 | |
| ESP32 GND | F12 | |
| ADXL345 GND | G12 | |
| OLED GND | H12 | |

Signal pairs (each row joins two female-to-male wires: one from the ESP32 pin, one from the module pin):

| Breadboard holes | ESP32 | Peripheral |
|---|---|---|
| A16, E16 | GPIO 12 | ADXL345 SCK |
| A17, E17 | GPIO 11 | ADXL345 SDA |
| A18, E18 | GPIO 13 | ADXL345 SDO |
| A19, E19 | GPIO 10 | ADXL345 CS |
| A22, E22 | GPIO 8 | OLED SDA |
| A23, E23 | GPIO 9 | OLED SCL |

Circuit trace check (green): GPIO 4 → B2 → (row 2) → resistor A2–A5 → (row 5) → C5 LED anode →
LED → C7 cathode → (row 7) → B7 → GND. The red side mirrors it on F–J. ✔

**Connecting the two LED returns (B7, I7) to ground:** pick one:
* **Option A (easiest with female-to-male wires):** run each return to its **own spare ESP32 GND
  pin** (female end on the ESP32 GND header pin, male end in B7 / I7). Dev boards have several GND pins.
* **Option B:** a male-to-male jumper from B7 to I12/J12 and one from I7 to the other free hole of
  the GND node (row 12, F–J).

Either way, every GND (ESP32, ADXL345, OLED, both LEDs) ends up on the same node.
**Do not move any GPIO assignment** if you re-arrange the breadboard. Only the holes change.

## 7. Fan power (separate 12 V circuit)

Standard 4-wire PC fan connector (Intel spec). **Colours vary between manufacturers: identify
pins by the connector's position/key or the fan's datasheet, not by colour alone.**

| Pin | Usual colour | Function | Connect to |
|---|---|---|---|
| 1 | black | GND | barrel adapter **−** terminal |
| 2 | yellow (or red) | +12 V | barrel adapter **+** terminal |
| 3 | green (or yellow) | tachometer | **nothing**: insulate the end |
| 4 | blue | PWM | **nothing**: insulate the end |

* Check the adapter label: 12 V DC and the centre-pin polarity symbol (usually **centre positive**).
  Confirm with a multimeter at the screw terminals **before** connecting the fan.
* With PWM left open, 4-wire fans normally run at **full speed** (the input is pulled up inside the
  fan). Verify on your fan: it should spin steadily at a fixed speed.
* Insulate unused wire ends (heat-shrink or electrical tape) so they cannot short.
* The fan supply has **no connection** to the ESP32, breadboard or sensor power.

## 8. Mechanical mounting of the sensor

* Fix the ADXL345 **rigidly** to the fan's **stationary frame** (never on anything that rotates).
  Best: a small screw/nylon bolt through the breakout's mounting hole into the frame, or a thin
  rigid adhesive (cyanoacrylate / epoxy). Thick foam tape damps vibration and spoils the data.
* Mark the orientation (e.g. arrow on the board towards the fan hub) and **keep it identical** for
  every recording; note any re-mounting in the session metadata (`--mount m2`).
* Strain-relieve the wires on the base so a tug cannot reach the sensor or the blades.
* Screw the fan to the MDF base with its 4 screws. Solve the guard mismatch (e.g. new matching
  guard, or drill matching holes in the MDF) **before** the first run. The fan must not run unguarded.
