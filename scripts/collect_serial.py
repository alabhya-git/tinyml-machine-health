"""Record labelled raw-vibration sessions from the ESP32 (COLLECT mode).

    python scripts/collect_serial.py --list
    python scripts/collect_serial.py --port COM5 --label NORMAL --duration 30 --mount m1
    python scripts/collect_serial.py --port COM5 --interactive --mount m1

Each run writes  data/recorded/<LABEL>/<session_id>.csv  (standard format)
and a  <session_id>.json  metadata sidecar (measured sample rate, gaps,
clipping, overruns, device/sensor settings, notes).

Good practice for a trustworthy dataset (see docs/hardware_bringup.md):
  * >= 8-10 independent sessions per label; restart the fan between sessions
  * re-mount / re-seat the sensor between some sessions (use --mount m1, m2 ...)
  * record on more than one day if you can
  * keep the label honest: one session = one physical condition
"""
from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import _common  # noqa: F401

from src.config import DATA_DIR, DspParams, load_config, write_json
from src.data.dataset import write_session_csv
from src.data.recorder import SessionRecorder
from src.serial_protocol.protocol import RawBatch
from src.serial_protocol.reader import SerialReader, list_ports

LABELS = ("OFF", "NORMAL", "IMBALANCE", "LOOSE_MOUNT", "ABNORMAL", "ANOMALY_BEARING", "ANOMALY_RUB", "ANOMALY_OTHER")


def wait_for(reader: SerialReader, pred, timeout: float):
    t_end = time.time() + timeout
    while time.time() < t_end:
        for m in reader.drain():
            if pred(m):
                return m
        time.sleep(0.05)
    return None


def record(reader: SerialReader, label: str, duration: float, mount: str, notes: str, out_dir: Path,
           fs: float, lsb: float, settle_s: float = 1.0) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    sid = f"{label.lower()}_{stamp}" + (f"_{mount}" if mount else "")
    reader.send("INFO")
    info = wait_for(reader, lambda m: isinstance(m, dict) and m.get("type") == "info", 3.0)
    reader.send("MODE COLLECT")
    first = wait_for(reader, lambda m: isinstance(m, RawBatch), 5.0)
    if first is None:
        raise SystemExit("no raw data within 5 s - check the sensor (send MODE DIAG in a serial monitor)")
    time.sleep(settle_s)
    reader.drain()  # discard settling period
    rec = SessionRecorder(label, sid, fs, lsb)
    if info:
        rec.info = info
    print(f"  recording {sid} for {duration:.0f} s ...", flush=True)
    t_end = time.time() + duration
    last_print = 0.0
    while time.time() < t_end:
        for m in reader.drain():
            rec.feed(m)
        if time.time() - last_print > 2:
            last_print = time.time()
            print(f"    {rec.n_samples:7d} samples  gaps={rec.gap_samples}  ({t_end - time.time():4.0f} s left)", flush=True)
        time.sleep(0.05)
    reader.send("MODE INFER")
    df, meta = rec.finalize(notes=notes, mount_id=mount)
    path = out_dir / label / f"{sid}.csv"
    write_session_csv(path, df)
    write_json(path.with_suffix(".json"), meta)
    fs_m = meta["measured_sample_rate_hz"]
    print(f"  saved {path}  n={meta['n_samples']}  {meta['duration_s']} s  measured fs={fs_m} Hz  "
          f"gaps={meta['gap_samples']} clipped={meta['clipped_samples']}")
    if fs_m and abs(fs_m - fs) / fs > load_config()["signal"]["sample_rate_tolerance"]:
        print(f"  WARNING: measured rate {fs_m} Hz is outside tolerance of the model's {fs} Hz - see troubleshooting.md")
    if meta["gap_samples"]:
        print("  WARNING: samples were lost (gaps). Close other serial programs; check the USB cable.")
    if meta["clipped_samples"]:
        print("  WARNING: clipping at +/-4 g detected - vibration too strong or sensor loose.")
    return path


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list serial ports and exit")
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=cfg["serial"]["baud"])
    ap.add_argument("--label", choices=LABELS)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--mount", default="", help="mounting session id, e.g. m1 (re-seat sensor -> m2)")
    ap.add_argument("--notes", default="")
    ap.add_argument("--out", default=str(DATA_DIR / "recorded"))
    ap.add_argument("--interactive", action="store_true", help="record several sessions with prompts")
    args = ap.parse_args()

    if args.list or not args.port:
        ports = list_ports()
        print("Serial ports:" if ports else "No serial ports found (driver? cable is charge-only?)")
        for dev, desc in ports:
            print(f"  {dev:10s} {desc}")
        if not args.port:
            return
    p = DspParams.from_config(cfg)
    reader = SerialReader(args.port, args.baud)
    reader.start()
    if wait_for(reader, lambda m: True, 4.0) is None and not reader.connected:
        raise SystemExit(f"could not open {args.port}: {reader.last_error}")
    out = Path(args.out)
    try:
        if args.interactive:
            print("Interactive recording. Empty label = quit.")
            while True:
                lab = input(f"Label {LABELS[:4]}: ").strip().upper()
                if not lab:
                    break
                if lab not in LABELS:
                    print("  unknown label")
                    continue
                notes = input("Notes (e.g. 'fan restarted, guard on'): ").strip()
                input("Set up the condition safely, then press Enter to start ...")
                record(reader, lab, args.duration, args.mount, notes, out, p.sample_rate_hz, p.lsb_g)
        else:
            if not args.label:
                raise SystemExit("--label is required (or use --interactive)")
            record(reader, args.label, args.duration, args.mount, args.notes, out, p.sample_rate_hz, p.lsb_g)
    finally:
        reader.send("MODE INFER")
        time.sleep(0.2)
        reader.stop()
    print(f"\nInspect: python scripts/inspect_dataset.py --data {out}")


if __name__ == "__main__":
    main()
