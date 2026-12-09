"""One command for the whole software pipeline.

    python scripts/run_pipeline.py                     # MaFaulDa (real rig), full pipeline + tests
    python scripts/run_pipeline.py --firmware          # also build the ESP32 firmware
    python scripts/run_pipeline.py --device COM12      # + on-device (hardware-in-the-loop) evaluation
    python scripts/run_pipeline.py --synthetic         # legacy v1 path: simulated fan, four_class

Data: run scripts/fetch_mafaulda.py once first (see README). Steps: train -> quantize ->
evaluate -> export_firmware -> [pio build] -> [stream_eval on the board] -> pytest.
Stops at the first failing step.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

import _common
from _common import ROOT


def run(step: str, args: list[str]) -> None:
    _common.banner(f"STEP: {step}")
    t0 = time.time()
    r = subprocess.run([sys.executable, *args], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"\nFAILED at step '{step}' (exit {r.returncode})")
    print(f"--- {step} done in {time.time() - t0:.1f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=None, help="data dir(s); default config data.default (MaFaulDa)")
    ap.add_argument("--synthetic", action="store_true", help="legacy: generate + train on simulated fan data")
    ap.add_argument("--device", default=None, help="serial port: run scripts/stream_eval.py on the flashed board")
    ap.add_argument("--class-set", default=None)
    ap.add_argument("--skip-generate", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--cv-folds", default="5")
    ap.add_argument("--firmware", action="store_true", help="also build firmware (PlatformIO)")
    a = ap.parse_args()

    t0 = time.time()
    if a.synthetic:
        if not a.skip_generate:
            run("generate synthetic dataset", ["scripts/generate_dataset.py"])
        a.data = a.data or ["data/synthetic/sessions"]
        a.class_set = a.class_set or "four_class"
    elif a.data is None and not (ROOT / "data" / "external" / "mafaulda" / "manifest.csv").exists():
        raise SystemExit("MaFaulDa data not found. Fetch it first (about 40 min, ~0.4 GB kept):
"
                         "  python scripts/fetch_mafaulda.py --subsets normal imbalance horizontal-misalignment
"
                         "  python scripts/fetch_mafaulda.py --subsets vertical-misalignment --max-per-group 25
"
                         "  python scripts/fetch_mafaulda.py --subsets underhang overhang --groups '/0g$' --max-per-group 12")
    train = ["scripts/train.py"]
    if a.data:
        train += ["--data", *a.data]
    if a.class_set:
        train += ["--class-set", a.class_set]
    run("train classifier + anomaly detector", train)
    run("quantize (float32 + INT8 TFLite)", ["scripts/quantize.py"])
    run("evaluate on held-out sessions", ["scripts/evaluate.py", "--cv-folds", a.cv_folds])
    run("export firmware headers", ["scripts/export_firmware.py"])
    if a.firmware:
        run("build ESP32 firmware", ["-c", "import subprocess,os,sys; sys.exit(subprocess.call([os.path.expanduser("
                                    "'~/.platformio/penv/Scripts/pio.exe'), 'run', '-e', 'esp32s3'], cwd='firmware'))"])
    if a.device:
        run("on-device evaluation (hardware-in-the-loop)", ["scripts/stream_eval.py", "--port", a.device])
    if not a.skip_tests:
        run("automated tests", ["-m", "pytest", "-q", "-W", "ignore::UserWarning"])
    print(f"\nPIPELINE COMPLETE in {time.time() - t0:.0f} s. Launch the dashboard with:\n"
          f"    streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
