"""Export sessions as Edge Impulse-compatible CSV files (optional course workflow).

    python scripts/export_edge_impulse.py --data data/recorded
    python scripts/export_edge_impulse.py --data data/synthetic/sessions --class-set four_class

Writes data/edge_impulse/{training,testing}/<label>.<session_id>.csv with columns
    timestamp,accX,accY,accZ     (timestamp in ms, acceleration in g)
Edge Impulse infers the label from the file-name prefix (text before the first '.').
Our session-level split is preserved (training/ vs testing/), so Edge Impulse
never sees windows of a test session during training. Reserved anomalies go
to testing/ only, labelled 'anomaly'.

Upload (Edge Impulse CLI, requires a free account - NOT needed for the local pipeline):
    edge-impulse-uploader --category training data/edge_impulse/training/*.csv
    edge-impulse-uploader --category testing  data/edge_impulse/testing/*.csv
See docs/edge_impulse_workflow.md. This script does not contact Edge Impulse.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import _common  # noqa: F401
import pandas as pd

from src.config import DATA_DIR, load_config, map_label
from src.data.dataset import load_sessions, split_sessions


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=[str(DATA_DIR / "synthetic" / "sessions")])
    ap.add_argument("--class-set", default=cfg["classes"]["active_set"], choices=list(cfg["classes"]["sets"]))
    ap.add_argument("--out", default=str(DATA_DIR / "edge_impulse"))
    args = ap.parse_args()

    reserved = set(cfg["classes"]["reserved_anomaly_labels"])
    sessions = load_sessions(args.data, expected_fs=cfg["signal"]["sample_rate_hz"])
    usable = []
    for s in sessions:
        if s.label in reserved:
            usable.append(s)
        elif (lab := map_label(s.label, cfg, args.class_set)) is not None:
            s.label = lab
            usable.append(s)
    sp = cfg["split"]
    splits = split_sessions(usable, (sp["train"], sp["val"], sp["test"]), sp["seed"], reserved)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    n = {"training": 0, "testing": 0}
    for split, cat in (("train", "training"), ("val", "training"), ("test", "testing"), ("reserved", "testing")):
        for s in splits[split]:
            label = "anomaly" if s.label in reserved else s.label.lower()
            df = pd.DataFrame({"timestamp": (s.timestamps_us - s.timestamps_us[0]) / 1000.0,
                               "accX": s.data[:, 0], "accY": s.data[:, 1], "accZ": s.data[:, 2]})
            path = out / cat / f"{label}.{s.session_id}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")
            n[cat] += 1
    print(f"Wrote {n['training']} training and {n['testing']} testing files to {out}")
    print("Edge Impulse settings to mirror this project: see docs/edge_impulse_workflow.md")


if __name__ == "__main__":
    main()
