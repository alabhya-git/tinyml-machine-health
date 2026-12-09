"""Flash the ESP32-S3 firmware on boards whose USB-UART auto-reset does not
enter the bootloader by itself (our 7Semi board: esptool's "default_reset"
times out with "No serial data received").

Why a separate script: opening the port with pyserial's defaults (DTR+RTS
asserted) glitches the reset line and reboots the chip into the normal app,
even after BOOT+RST was done by hand. Here the port is opened with both lines
released and handed to esptool already open, so the chip stays in download mode.

    python scripts/flash_esp32.py --port COM12                 # env esp32s3
    python scripts/flash_esp32.py --port COM12 --env esp32s3_odr3200_test

Order of attempts:
  0. chip already in download mode -> flash straight away
  1. a slow DTR/RTS reset sequence (works on boards with a full auto-reset circuit)
  2. otherwise: HOLD the BOOT button. On our board RTS reaches EN but DTR does
     not reach IO0, so the script pulses reset every ~2.5 s and the first reset
     that happens while BOOT is held lands in the ROM bootloader.
Build first with `pio run -e <env>` (this script only flashes).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import serial

ROOT = Path(__file__).resolve().parents[1]
PIO_HOME = Path(os.environ.get("PLATFORMIO_CORE_DIR", Path.home() / ".platformio"))


def _esptool():
    pkg = PIO_HOME / "packages" / "tool-esptoolpy"
    sys.path.insert(0, str(pkg))
    import esptool  # noqa: E402  (PlatformIO's bundled esptool)

    return esptool


def _read_for(s: serial.Serial, seconds: float) -> str:
    t0, buf = time.time(), b""
    while time.time() - t0 < seconds:
        buf += s.read(4096)
    return buf.decode(errors="replace")


def enter_download_mode(s: serial.Serial, wait_manual_s: float) -> bool:
    s.reset_input_buffer()
    # (DTR, RTS) through the usual 2-transistor circuit: RTS -> EN low, DTR -> IO0 low
    s.dtr, s.rts = False, True   # hold in reset
    time.sleep(0.25)
    s.dtr, s.rts = True, False   # release reset while IO0 is held low
    time.sleep(0.6)
    s.dtr = False
    if "DOWNLOAD" in _read_for(s, 1.2):
        print("auto-reset: chip is in download mode")
        return True
    # Fallback: RTS alone does reach EN on our board, DTR does not reach IO0.
    # So the user holds BOOT (IO0 low) and this loop keeps pulsing reset; the
    # first reset that happens while BOOT is held lands in the ROM bootloader.
    # (Tapping RST by hand while holding BOOT also works.)
    print("\nAuto-reset did not reach the bootloader.")
    print("PRESS AND HOLD the BOOT button on the ESP32 board until this says 'download mode'.")
    print(f"Resetting the chip every ~2.5 s for up to {wait_manual_s:.0f} s ...", flush=True)
    t0 = time.time()
    while time.time() - t0 < wait_manual_s:
        s.reset_input_buffer()
        s.dtr, s.rts = False, True
        time.sleep(0.12)
        s.rts = False
        txt = _read_for(s, 1.5)
        boot = [l.strip() for l in txt.splitlines() if "boot:" in l]
        if "waiting for download" in txt or "DOWNLOAD(" in txt:
            print("chip is in download mode - you can release BOOT", flush=True)
            time.sleep(0.3)
            s.reset_input_buffer()
            return True
        print(f"  t={time.time() - t0:5.1f}s  {boot[-1] if boot else 'no ROM boot line seen'}", flush=True)
        time.sleep(0.8)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--env", default="esp32s3", help="PlatformIO environment whose build to flash")
    ap.add_argument("--baud", type=int, default=460800)
    ap.add_argument("--wait", type=float, default=90.0, help="seconds to wait for manual BOOT+RST")
    args = ap.parse_args()

    build = ROOT / "firmware" / ".pio" / "build" / args.env
    app0 = PIO_HOME / "packages" / "framework-arduinoespressif32" / "tools" / "partitions" / "boot_app0.bin"
    images = [("0x0", build / "bootloader.bin"), ("0x8000", build / "partitions.bin"),
              ("0xe000", app0), ("0x10000", build / "firmware.bin")]
    missing = [str(p) for _, p in images if not p.exists()]
    if missing:
        print("missing build outputs (run `pio run -e %s` first):\n  %s" % (args.env, "\n  ".join(missing)))
        return 2

    esptool = _esptool()
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = args.port, 115200, 0.1
    s.dtr, s.rts = False, False  # open WITHOUT touching EN / IO0
    t_wait = time.time()
    while True:  # another program (e.g. the web console tab) may still hold the port
        try:
            s.open()
            break
        except serial.SerialException:
            if time.time() - t_wait > args.wait:
                print(f"{args.port} stays busy - close the website tab / serial monitor and retry")
                return 1
            if int(time.time() - t_wait) % 10 == 0:
                print(f"{args.port} is busy (website or serial monitor open?) - waiting ...", flush=True)
            time.sleep(1)
    from esptool.targets import ESP32S3ROM

    try:
        esp = None
        try:  # already sitting in download mode (e.g. from an earlier attempt)?
            esp = ESP32S3ROM(s, 115200)
            esp.connect("no_reset", attempts=1, warnings=False)
            print("chip was already in download mode")
        except Exception:
            esp = None
        if esp is None:
            if not enter_download_mode(s, args.wait):
                print("chip never reported download mode; nothing flashed")
                return 1
            esp = ESP32S3ROM(s, 115200)
            esp.connect("no_reset")
        argv = ["--chip", "esp32s3", "--baud", str(args.baud), "--before", "no_reset", "--after", "hard_reset",
                "write_flash", "-z", "--flash_mode", "dio", "--flash_freq", "80m", "--flash_size", "4MB"]
        for addr, path in images:
            argv += [addr, str(path)]
        esptool.main(argv, esp=esp)
    finally:
        try:
            s.close()
        except Exception:
            pass
    print(f"flashed {args.env} -> {args.port}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
