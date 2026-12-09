"""Fetch individual fan recordings from the DCASE 2020 Task 2 development set
(MIMII "fan" machine, 16 kHz WAV, 10 s clips) WITHOUT downloading the 8 GB zip:
the zip's central directory and the selected members are read with HTTP range
requests.

Source: https://zenodo.org/records/3678171 (CC BY 4.0). Cite:
  Koizumi et al., "Description and Discussion on DCASE2020 Challenge Task2", 2020
  Purohit et al., "MIMII Dataset", DCASE Workshop 2019

    python scripts/fetch_dcase_fan.py --list                      # what is in the archive
    python scripts/fetch_dcase_fan.py --ids 00 02 --per-class 20  # test normal + anomaly
    python scripts/fetch_dcase_fan.py --ids 00 --split train --per-class 200

Files land in data/external/dcase2020_fan/<split>/ with their original names
(e.g. anomaly_id_00_00000012.wav); a manifest.csv lists file, machine id, label.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.remote_zip import open_remote_zip  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
URL = "https://zenodo.org/records/3678171/files/dev_data_fan.zip?download=1"
OUT = ROOT / "data" / "external" / "dcase2020_fan"
NAME_RE = re.compile(r"fan/(train|test)/(normal|anomaly)_id_(\d\d)_(\d+)\.wav$")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="+", default=["00"], help="machine ids (00 02 04 06)")
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--per-class", type=int, default=20, help="files per (id, label); 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--list", action="store_true", help="only print archive contents summary")
    args = ap.parse_args()

    z = open_remote_zip(URL)
    groups: dict[tuple, list[str]] = {}
    for name in z.namelist():
        m = NAME_RE.search(name)
        if m:
            groups.setdefault((m.group(1), m.group(3), m.group(2)), []).append(name)
    if args.list:
        print(f"archive {z.fp.raw.size / 1e9:.2f} GB")
        for k in sorted(groups):
            print(f"  {k[0]:5s} id_{k[1]} {k[2]:8s} {len(groups[k]):5d} files")
        return 0

    rng = random.Random(args.seed)
    out = args.out / args.split
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mid in args.ids:
        for label in ("normal", "anomaly"):
            names = sorted(groups.get((args.split, mid, label), []))
            if not names:
                continue
            pick = names if args.per_class <= 0 else rng.sample(names, min(args.per_class, len(names)))
            for i, name in enumerate(sorted(pick)):
                dst = out / Path(name).name
                if not dst.exists():
                    dst.write_bytes(z.read(name))
                rows.append({"file": f"{args.split}/{dst.name}", "machine_id": mid, "label": label, "split": args.split})
                print(f"\r{args.split} id_{mid} {label:8s} {i + 1}/{len(pick)}", end="", flush=True)
            print()
    man = args.out / "manifest.csv"
    old = []
    if man.exists():
        with man.open() as fh:
            old = [r for r in csv.DictReader(fh)]
    seen = {r["file"] for r in rows}
    rows = [r for r in old if r["file"] not in seen] + rows
    with man.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "machine_id", "label", "split"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["file"]))
    print(f"{len(rows)} files listed in {man}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
