"""Latency / size benchmark - clearly separating HOST measurements, BUILD-TIME
static figures and ON-DEVICE measurements.

    python scripts/benchmark.py                 # host timings + model sizes
    python scripts/benchmark.py --firmware      # + PlatformIO build sizes (needs pio)
    python scripts/benchmark.py --device COM5   # + real ESP32 timings from telemetry

Nothing here is estimated or invented: each number says where it came from.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import time
from pathlib import Path

import _common  # noqa: F401
import numpy as np

from src.config import FIRMWARE_DIR, MODELS_DIR, REPORTS_DIR, read_json, write_json
from src.data.synthetic import VibrationSimulator


def host_timings(n: int = 300) -> dict:
    from src.inference.pipeline import MotorMonitor
    from src.dsp.features import extract_features

    res = {}
    sim = VibrationSimulator(seed=1, condition="LOOSE_MOUNT")
    x = sim.generate(1024 + 512 * (n - 1))
    for backend in ("int8", "float32", "int8_reference"):
        mon = MotorMonitor(backend=backend)
        preds = mon.push_samples(x)
        res[backend] = {k: float(np.median([p[k] for p in preds])) for k in ("dsp_ms", "inference_ms", "anomaly_ms", "total_ms")}
    w = x[:1024]
    t0 = time.perf_counter()
    for _ in range(n):
        extract_features(w, mon.dsp)
    res["numpy_feature_extraction_ms_mean"] = (time.perf_counter() - t0) / n * 1e3
    return res


def firmware_sizes() -> dict:
    pio = shutil.which("pio") or str(Path.home() / ".platformio" / "penv" / "Scripts" / "pio.exe")
    if not Path(pio).exists():
        return {"status": "PlatformIO not found - not built"}
    out = {}
    for env in ("esp32s3", "esp32s3_builtin"):
        r = subprocess.run([pio, "run", "-e", env], cwd=FIRMWARE_DIR, capture_output=True, text=True)
        txt = r.stdout + r.stderr
        ram = re.search(r"RAM:.*?used (\d+) bytes from (\d+)", txt)
        flash = re.search(r"Flash:.*?used (\d+) bytes from (\d+)", txt)
        out[env] = {
            "build_ok": r.returncode == 0,
            "static_ram_bytes": int(ram.group(1)) if ram else None,
            "ram_total_bytes": int(ram.group(2)) if ram else None,
            "flash_bytes": int(flash.group(1)) if flash else None,
            "app_partition_bytes": int(flash.group(2)) if flash else None,
            "note": "static allocation at link time (globals + buffers); excludes heap/stack used at run time",
        }
    return out


def device_timings(port: str, seconds: float = 20.0) -> dict:
    from src.serial_protocol.reader import SerialReader

    r = SerialReader(port)
    r.start()
    time.sleep(1.0)
    r.send("MODE INFER")
    r.send("INFO")
    t_end, preds, info = time.time() + seconds, [], None
    while time.time() < t_end:
        for m in r.drain():
            if isinstance(m, dict) and m.get("type") == "prediction" and m.get("source") == "esp32-adxl345":
                preds.append(m)
            elif isinstance(m, dict) and m.get("type") == "info":
                info = m
        time.sleep(0.05)
    r.stop()
    if not preds:
        return {"status": "no on-device predictions received (sensor connected? MODE INFER?)"}
    keys = ("dsp_ms", "inference_ms", "anomaly_ms", "total_ms", "sample_rate_hz")
    return {
        "windows": len(preds),
        "median": {k: float(np.median([p[k] for p in preds])) for k in keys},
        "max": {k: float(np.max([p[k] for p in preds])) for k in keys},
        "dropped_samples_last": preds[-1].get("dropped_samples"),
        "free_heap_min": int(min(p.get("free_heap", 0) for p in preds)),
        "tensor_arena_used": (info or {}).get("tensor_arena_used"),
        "flash_bytes": (info or {}).get("flash_bytes"),
        "psram_found": (info or {}).get("psram_found"),
        "backend": preds[-1].get("backend"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--firmware", action="store_true", help="build firmware and record sizes")
    ap.add_argument("--device", help="serial port of a running ESP32 to record on-device timings")
    args = ap.parse_args()

    meta = read_json(MODELS_DIR / "metadata.json")
    out_path = REPORTS_DIR / "metrics" / "benchmark.json"
    report = read_json(out_path) if out_path.exists() else {}
    report["model_version"] = meta["model_version"]
    report["model_sizes_bytes"] = {
        "float32_tflite": meta["tflite"]["float32"]["size_bytes"],
        "int8_tflite": meta["tflite"]["int8"]["size_bytes"],
        "parameters": meta["training"]["params"],
    }
    _common.banner("Host timings (laptop CPU - NOT ESP32 performance)")
    report["host_measurement"] = host_timings()
    report["host_measurement"]["machine"] = "development laptop (Python/numpy + tf.lite reference kernels)"
    for k, v in report["host_measurement"].items():
        print(f"  {k:32s} {v}")
    if args.firmware:
        _common.banner("Firmware build sizes (PlatformIO, static link-time figures)")
        report["firmware_build"] = firmware_sizes()
        for k, v in report["firmware_build"].items():
            print(f"  {k:18s} {v}")
    if args.device:
        _common.banner(f"On-device timings from ESP32 telemetry on {args.device}")
        report["esp32_measurement"] = device_timings(args.device)
        print(report["esp32_measurement"])
    elif "esp32_measurement" not in report:
        report["esp32_measurement"] = {"status": "NOT MEASURED YET - hardware not assembled. "
                                                 "Run: python scripts/benchmark.py --device COMx"}
    write_json(out_path, report)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
