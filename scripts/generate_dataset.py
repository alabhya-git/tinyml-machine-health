"""Generate the reproducible SYNTHETIC vibration dataset.

    python scripts/generate_dataset.py                 # defaults from config/project.yaml
    python scripts/generate_dataset.py --sessions-per-class 40 --duration 12

Each session is an independent simulated machine (new fan unit / mounting /
sensor placement / speed draw) with its own seed derived from
SeedSequence([base_seed, condition_index, session_index]), so adding sessions
never changes existing ones. Output:

    data/synthetic/sessions/<LABEL>/<session_id>.csv   (standard CSV format)
    data/synthetic/manifest.csv                        (per-session parameters)
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

from src.config import DATA_DIR, DspParams, load_config
from src.data.dataset import session_frame, write_session_csv
from src.data.synthetic import ALL_CONDITIONS, ANOMALY_CONDITIONS, generate_session


def main() -> None:
    cfg = load_config()
    syn = cfg["synthetic"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DATA_DIR / "synthetic"))
    ap.add_argument("--sessions-per-class", type=int, default=syn["sessions_per_class"])
    ap.add_argument("--anomaly-sessions", type=int, default=syn["anomaly_sessions_per_type"])
    ap.add_argument("--duration", type=float, default=syn["session_duration_s"])
    ap.add_argument("--seed", type=int, default=syn["seed"])
    ap.add_argument("--keep", action="store_true", help="do not delete existing synthetic data first")
    args = ap.parse_args()

    p = DspParams.from_config(cfg)
    out = Path(args.out)
    sessions_dir = out / "sessions"
    if sessions_dir.exists() and not args.keep:
        shutil.rmtree(sessions_dir)
    t0 = time.time()
    rows = []
    for ci, cond in enumerate(ALL_CONDITIONS):
        n_sess = args.anomaly_sessions if cond in ANOMALY_CONDITIONS else args.sessions_per_class
        for si in range(n_sess):
            seed = np.random.SeedSequence([args.seed, ci, si])
            data, machine, cparams = generate_session(
                cond, args.duration, p.sample_rate_hz, seed, p.lsb_g, p.max_counts
            )
            sid = f"syn_{cond.lower()}_{si:03d}"
            df = session_frame(sid, cond, "synthetic", data, p.sample_rate_hz)
            path = sessions_dir / cond / f"{sid}.csv"
            write_session_csv(path, df)
            clip = int(np.sum(np.abs(np.rint(data / p.lsb_g)) >= p.max_counts))
            rows.append(
                {
                    "session_id": sid,
                    "label": cond,
                    "source": "synthetic",
                    "file": str(path.relative_to(out)).replace("\\", "/"),
                    "n_samples": len(data),
                    "sample_rate_hz": p.sample_rate_hz,
                    "duration_s": len(data) / p.sample_rate_hz,
                    "f_rot_hz": round(machine.f_rot_hz * cparams.speed_factor, 3),
                    "n_blades": machine.n_blades,
                    "resonance_hz": round(machine.resonance_hz, 1),
                    "clipped_samples": clip,
                    "reserved_anomaly": cond in ANOMALY_CONDITIONS,
                }
            )
        print(f"  {cond:16s} {n_sess:3d} sessions x {args.duration:g} s")
    man = pd.DataFrame(rows)
    man.to_csv(out / "manifest.csv", index=False, lineterminator="\n")
    print(f"\nWrote {len(man)} sessions ({man.n_samples.sum():,} samples) to {out} in {time.time() - t0:.1f} s")
    print("NOTE: this is SIMULATED data. Retrain on recorded ADXL345 data before trusting hardware results.")


if __name__ == "__main__":
    main()
