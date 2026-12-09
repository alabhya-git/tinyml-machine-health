"""Fetch + convert MaFaulDa (Machinery Fault Database, SMT/COPPE/UFRJ) recordings
without downloading the 13 GB archives: each CSV member is pulled out of the
remote zip with HTTP range requests, converted, and only the compact result is
kept.

Source : https://www02.smt.ufrj.br/~offshore/mfs/page_01.html
Rig    : SpectraQuest ABVT machinery fault simulator, 50 kHz, 5 s per recording
CSV    : tachometer, underhang accel (axial, radial, tangential),
         overhang accel (axial, radial, tangential), microphone
Units  : not stated by the authors; kept as "dataset units" (see README note).

Output (one .npz per recording) under data/external/mafaulda/<subset>/<group path>/<name>.npz:
    under   float32 (n, 3)  underhang triaxial accel, resampled to --fs (default 3200 Hz)
    over    float32 (n, 3)  overhang  triaxial accel, same rate
    mic     int16   (m,)    microphone at 16 kHz (scaled by mic_scale)
    rot_hz  float           shaft rotation frequency from the tachometer
    name_hz float           rotation frequency encoded in the file name
plus manifest.csv (subset, fault, severity_label, severity_value, rot_hz, file).

    python scripts/fetch_mafaulda.py --subsets normal imbalance horizontal-misalignment
    python scripts/fetch_mafaulda.py --subsets underhang overhang --max-per-group 6
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.remote_zip import open_remote_zip  # noqa: E402

BASE = "https://www02.smt.ufrj.br/~offshore/mfs/database/mafaulda/{}.zip"
SUBSETS = ["normal", "imbalance", "horizontal-misalignment", "vertical-misalignment", "underhang", "overhang"]
OUT = ROOT / "data" / "external" / "mafaulda"
FS_IN = 50000


def parse_member(subset: str, name: str) -> dict | None:
    """normal/12.288.csv, imbalance/6g/12.288.csv, horizontal-misalignment/0.5mm/..., underhang/ball_fault/6g/..."""
    if not name.endswith(".csv"):
        return None
    parts = name.split("/")
    group = "/".join(parts[1:-1])
    m = re.match(r"([0-9.]+)\.csv$", parts[-1])
    name_hz = float(m.group(1)) if m else float("nan")
    sev_label, sev_val, fault = "", float("nan"), subset
    nums = re.findall(r"([0-9.]+)\s*(g|mm)", group)
    if nums:
        sev_val = float(nums[-1][0])
        sev_label = f"{nums[-1][0]}{nums[-1][1]}"
    if subset in ("underhang", "overhang"):
        fault = f"{subset}_{parts[1]}" if len(parts) > 2 else subset  # e.g. underhang_ball_fault
    return {"subset": subset, "group": group, "fault": fault, "severity_label": sev_label,
            "severity_value": sev_val, "name_hz": name_hz, "member": name}


def tach_frequency(tach: np.ndarray, fs: float) -> float:
    """Rotation frequency from the once-per-revolution tachometer pulse train (FFT peak, 3-70 Hz)."""
    x = tach - tach.mean()
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / fs)
    band = (f >= 3) & (f <= 70)
    k = np.argmax(spec * band)
    if 1 <= k < len(spec) - 1:  # parabolic interpolation
        a, b, c = np.log(spec[k - 1:k + 2] + 1e-12)
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    return float(k * (f[1] - f[0]))


def convert(raw: bytes, fs_out: int) -> dict:
    a = np.loadtxt(io.StringIO(raw.decode()), delimiter=",", dtype=np.float64)
    up, down = _ratio(fs_out)
    under = resample_poly(a[:, 1:4], up, down, axis=0).astype(np.float32)   # polyphase FIR = anti-aliased
    over = resample_poly(a[:, 4:7], up, down, axis=0).astype(np.float32)
    mic16 = resample_poly(a[:, 7], 8, 25)
    mic_scale = float(np.abs(mic16).max() / 32000 + 1e-12)
    return {"under": under, "over": over, "mic": np.round(mic16 / mic_scale).astype(np.int16),
            "mic_scale": mic_scale, "rot_hz": tach_frequency(a[:, 0], FS_IN)}


def _ratio(fs_out: int) -> tuple[int, int]:
    from math import gcd
    g = gcd(fs_out, FS_IN)
    return fs_out // g, FS_IN // g


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsets", nargs="+", default=["normal"], choices=SUBSETS)
    ap.add_argument("--max-per-group", type=int, default=0, help="limit recordings per folder (0 = all), spread over speeds")
    ap.add_argument("--groups", default="", help="regex: only folders matching it (e.g. '/0g$')")
    ap.add_argument("--fs", type=int, default=3200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    lock = threading.Lock()
    man_path = args.out / "manifest.csv"
    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["subset", "group", "fault", "severity_label", "severity_value", "name_hz", "rot_hz", "file"]
    done: dict[str, dict] = {}
    if man_path.exists():
        with man_path.open() as fh:
            done = {r["file"]: r for r in csv.DictReader(fh)}

    def save_manifest():
        with man_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(sorted(done.values(), key=lambda r: r["file"]))

    for subset in args.subsets:
        z0 = open_remote_zip(BASE.format(subset))
        items = [p for p in (parse_member(subset, n) for n in z0.namelist()) if p]
        groups: dict[str, list] = {}
        for it in items:
            groups.setdefault(it["group"], []).append(it)
        if args.list:
            for g, lst in sorted(groups.items()):
                print(f"{subset:24s} {g or '(root)':28s} {len(lst):4d} files")
            continue
        todo = []
        for g, lst in sorted(groups.items()):
            if args.groups and not re.search(args.groups, g):
                continue
            lst = sorted(lst, key=lambda r: r["name_hz"])
            if args.max_per_group and len(lst) > args.max_per_group:
                idx = np.linspace(0, len(lst) - 1, args.max_per_group).round().astype(int)
                lst = [lst[i] for i in sorted(set(idx))]
            todo += lst
        todo = [it for it in todo if f"{subset}/{it['member'].split('/', 1)[1][:-4]}.npz" not in done]
        print(f"{subset}: {len(items)} recordings in archive, {len(todo)} to fetch", flush=True)
        local = threading.local()

        def work(it):
            if not hasattr(local, "z"):
                local.z = open_remote_zip(BASE.format(subset))
            rel = f"{subset}/{it['member'].split('/', 1)[1][:-4]}.npz"
            for attempt in range(4):
                try:
                    raw = local.z.read(it["member"])
                    break
                except Exception:
                    time.sleep(3 * (attempt + 1))
                    local.z = open_remote_zip(BASE.format(subset))
            else:
                return f"FAILED {it['member']}"
            c = convert(raw, args.fs)
            dst = args.out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, under=c["under"], over=c["over"], mic=c["mic"], mic_scale=c["mic_scale"],
                                rot_hz=c["rot_hz"], name_hz=it["name_hz"], fs=args.fs, fs_mic=16000)
            row = {k: it.get(k, "") for k in fields}
            row.update({"rot_hz": f"{c['rot_hz']:.3f}", "file": rel})
            with lock:
                done[rel] = row
                if len(done) % 10 == 0:
                    save_manifest()
            return rel

        t0 = time.time()
        with ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(work, it) for it in todo]
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                el = time.time() - t0
                print(f"  [{subset}] {i}/{len(todo)}  {el / 60:5.1f} min  eta {el / i * (len(todo) - i) / 60:5.1f} min  {r}", flush=True)
        save_manifest()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
