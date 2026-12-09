"""MaFaulDa recordings (converted by scripts/fetch_mafaulda.py) -> Session objects.

Label scheme (project labels):
    normal                        -> NORMAL            severity 0
    imbalance/<m>g                -> IMBALANCE         severity m / 35 g
    horizontal-misalignment/<d>mm -> MISALIGN_H        severity d / 2.0 mm
    vertical-misalignment/<d>mm   -> MISALIGN_V        severity d / 1.90 mm
    (class set "machine" merges both into MISALIGNMENT, "machine4" keeps them apart)
    underhang|overhang/*/0g       -> ANOMALY_BEARING   (reserved: never trained on)

Sensor emulation: the underhang triaxial accelerometer (axial, radial,
tangential -> x, y, z) is scaled by UNIT_TO_G and quantised exactly like the
ADXL345 in full-resolution mode (3.9 mg/LSB, clipped to the configured range).
The streamed-to-ESP32 path sends these same integer counts, so training,
laptop inference and on-device inference all see identical numbers.

UNITS CAVEAT: MaFaulDa does not document the units of its accelerometer
columns. We take 1 dataset unit = 1 g (UNIT_TO_G = 1.0). This changes absolute
amplitudes only (it is the same scale for every class), but it means absolute
"g" values on MaFaulDa streams must not be compared with ISO vibration limits.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.data.dataset import Session

UNIT_TO_G = 1.0
SEVERITY_FULL_SCALE = {"imbalance": 35.0, "horizontal-misalignment": 2.0, "vertical-misalignment": 1.90}
LABELS = {
    "normal": "NORMAL",
    "imbalance": "IMBALANCE",
    "horizontal-misalignment": "MISALIGN_H",   # class set "machine" maps both to MISALIGNMENT
    "vertical-misalignment": "MISALIGN_V",
    "underhang": "ANOMALY_BEARING",
    "overhang": "ANOMALY_BEARING",
}
SOURCE = "mafaulda"


def quantise_like_adxl(acc_g: np.ndarray, lsb_g: float, max_counts: int) -> np.ndarray:
    c = np.clip(np.rint(np.asarray(acc_g, np.float64) / lsb_g), -max_counts - 1, max_counts)
    return c.astype(np.int16)


def load_mafaulda_sessions(root: str | Path, fs_expected: float, lsb_g: float, max_counts: int,
                           subsets: tuple[str, ...] | None = None) -> list[Session]:
    root = Path(root)
    man = root / "manifest.csv"
    if not man.exists():
        raise FileNotFoundError(f"{man} not found - run scripts/fetch_mafaulda.py first")
    sessions: list[Session] = []
    with man.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        subset = r["subset"]
        if subsets and subset not in subsets:
            continue
        label = LABELS.get(subset)
        if label is None:
            continue
        if label == "ANOMALY_BEARING" and r["group"].split("/")[-1] != "0g":
            continue  # bearing fault combined with an added imbalance mass: ambiguous, skip
        with np.load(root / r["file"]) as z:
            fs = float(z["fs"])
            if abs(fs - fs_expected) > 1e-6:
                raise ValueError(f"{r['file']}: converted at {fs} Hz, model expects {fs_expected} Hz "
                                 "(re-run fetch_mafaulda.py --fs ...)")
            counts = quantise_like_adxl(z["under"] * UNIT_TO_G, lsb_g, max_counts)
            rot_hz = float(z["name_hz"])  # authors' tachometer-derived speed (file name)
            rot_hz_tach = float(z["rot_hz"])  # our FFT estimate; can lock onto 2x at low speed
        sev_raw = float(r["severity_value"]) if r["severity_value"] not in ("", "nan") else 0.0
        full = SEVERITY_FULL_SCALE.get(subset)
        severity = min(1.0, sev_raw / full) if full else 0.0
        sid = f"maf-{r['file'][:-4].replace('/', '-')}"
        n = counts.shape[0]
        sessions.append(Session(
            session_id=sid, label=label, source=SOURCE,
            data=counts.astype(np.float64) * lsb_g,
            timestamps_us=np.rint(np.arange(n) * 1e6 / fs).astype(np.int64),
            path=str(root / r["file"]),
            meta={"subset": subset, "group": r["group"], "fault": r["fault"],
                  "severity": severity, "severity_label": r["severity_label"],
                  "rot_hz": rot_hz, "rot_hz_tach_fft": rot_hz_tach, "clipped": int(np.sum(np.abs(counts) >= max_counts))},
        ))
    return sessions
