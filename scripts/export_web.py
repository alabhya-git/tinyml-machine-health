"""Export the static web demo console's data (web/data/).

    python scripts/export_web.py

Writes
  web/data/manifest.json   model info, tier params, metrics, recording list (+ the ESP32's own
                           recorded outputs for each recording, from reports/metrics/device_predictions.csv)
  web/data/rec/<n>.bin     held-out recordings as int16 little-endian ADXL345 counts, x,y,z interleaved

Only HELD-OUT recordings (test split + reserved bearing faults) are exported: the demo
never shows the model a recording it was trained on.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import _common  # noqa: F401
import numpy as np

from src.config import MODELS_DIR, REPORTS_DIR, DspParams, load_config, read_json, write_json
from src.data.processed import load_for_model
from src.serial_protocol.hil import FULL_SCALE, catalogue, demo_playlist

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "data"
PER_GROUP = 3


def main() -> None:
    cfg = load_config()
    meta = read_json(MODELS_DIR / "metadata.json")
    pre = read_json(MODELS_DIR / "preprocessing.json")
    p = DspParams.from_dict(pre["dsp"])
    cat = catalogue(load_for_model(cfg, meta, p), meta, p.lsb_g)

    chosen = {r.session_id: r for r in demo_playlist(cat, web=True)}
    story = list(chosen)
    groups = defaultdict(list)
    for r in cat:
        groups[(r.label, r.severity_label, r.fault if r.label.startswith("ANOMALY") else "")].append(r)
    for key, lst in groups.items():
        lst = sorted(lst, key=lambda r: r.rot_hz)
        n = 1 if key[0].startswith("ANOMALY") else PER_GROUP
        for i in np.linspace(0, len(lst) - 1, min(n, len(lst))).round().astype(int):
            chosen.setdefault(lst[i].session_id, lst[i])

    dev = defaultdict(list)
    pred_csv = REPORTS_DIR / "metrics" / "device_predictions.csv"
    if pred_csv.exists():
        with pred_csv.open() as fh:
            for row in csv.DictReader(fh):
                if row["session_id"] in chosen:
                    dev[row["session_id"]].append({
                        "c": row["dev_class"], "s": round(float(row["dev_severity"]), 4),
                        "a": round(float(row["dev_score"]), 3), "u": row["dev_unknown"] == "True",
                        "t": row["dev_tier"], "h": int(row["dev_health"]), "r": round(float(row["dev_rot_hz"]), 2),
                        "ms": round(float(row["total_ms"]), 2)})

    (OUT / "rec").mkdir(parents=True, exist_ok=True)
    for f in (OUT / "rec").glob("*.bin"):
        f.unlink()
    recs = []
    for i, (sid, r) in enumerate(sorted(chosen.items(), key=lambda kv: (kv[1].label, kv[1].severity, kv[1].rot_hz))):
        fn = f"rec/{i:03d}.bin"
        (OUT / fn).write_bytes(np.ascontiguousarray(r.counts, dtype="<i2").tobytes())
        recs.append({"id": sid, "file": fn, "title": r.title, "label": r.label, "severity": round(r.severity, 4),
                     "size": r.severity_label, "fault": r.fault, "rot_hz": round(r.rot_hz, 3), "split": r.split,
                     "n": int(len(r.counts)), "device": dev.get(sid, [])})
    dev_eval = read_json(REPORTS_DIR / "metrics" / "device_eval.json") if (REPORTS_DIR / "metrics" / "device_eval.json").exists() else {}
    off_eval = read_json(REPORTS_DIR / "metrics" / "evaluation.json")
    write_json(OUT / "manifest.json", {
        "model_version": meta["model_version"], "class_names": meta["class_names"],
        "sample_rate_hz": p.sample_rate_hz, "window": p.window_length, "hop": p.hop_length, "lsb_g": p.lsb_g,
        "health": meta.get("health", {}), "full_scale": {k: list(v) for k, v in FULL_SCALE.items()},
        "int8_bytes": meta["tflite"]["int8"]["size_bytes"], "num_features": p.num_features,
        "story": story, "recordings": recs,
        "device_eval": {k: dev_eval.get(k) for k in ("recordings", "windows", "class_accuracy", "severity_mae_fault_windows",
                                                     "tier_accuracy", "tier_within_one", "unknown_fault_detection_rate",
                                                     "unknown_fault_not_healthy_rate", "known_false_unknown_rate",
                                                     "rpm_within_5pct", "latency_ms", "device_vs_laptop", "confusion_matrix",
                                                     "severity_mae_by_size")},
        "offline_eval": {"cv": off_eval.get("cross_validation", {}), "anomaly_auc": off_eval.get("anomaly", {}).get("roc_auc"),
                         "baselines": {k: off_eval["classification"][k]["test"]["accuracy"] for k in
                                       ("tflite_int8", "tflite_float32", "baseline_logreg_all_features", "baseline_rms_threshold")}},
    })
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"exported {len(recs)} held-out recordings ({len(story)} in the demo story), {size / 1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
