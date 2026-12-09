"""Hardware-in-the-loop evaluation: stream held-out recordings into the ESP32 and
score the DEVICE's own predictions against the dataset labels.

    python scripts/stream_eval.py --port COM12                    # all test + reserved sessions
    python scripts/stream_eval.py --port COM12 --per-group 2      # quick run (2 recordings per fault size)

What runs where
  laptop : reads recordings, sends ADXL345-format integer counts over USB,
           (also runs the same INT8 pipeline locally, only to measure agreement)
  ESP32  : windowing, FFT features, INT8 multi-task model, K-means unknown-fault
           score, health tiers - everything it does with live sensor data

Outputs reports/metrics/device_eval.json, device_eval.md, device_predictions.csv
"""
from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict

import _common  # noqa: F401
import numpy as np

from src.config import MODELS_DIR, REPORTS_DIR, DspParams, load_config, read_json, write_json
from src.data.processed import load_for_model
from src.inference.health import TIERS, HealthParams, tier_of_level, true_level
from src.inference.pipeline import MotorMonitor
from src.serial_protocol.stream_client import StreamClient


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--per-group", type=int, default=0, help="max recordings per (label, fault size); 0 = all")
    ap.add_argument("--splits", nargs="+", default=["test", "reserved"])
    ap.add_argument("--no-laptop", action="store_true", help="skip the laptop agreement check")
    args = ap.parse_args()

    cfg = load_config()
    meta = read_json(MODELS_DIR / "metadata.json")
    pre = read_json(MODELS_DIR / "preprocessing.json")
    p = DspParams.from_dict(pre["dsp"])
    names = meta["class_names"]
    hp = HealthParams.from_dict(meta.get("health"))
    sessions = load_for_model(cfg, meta, p)
    chosen = []
    for split in args.splits:
        groups = defaultdict(list)
        for sid in meta["dataset"]["session_ids"].get(split, []):
            s = sessions[sid]
            groups[(s.label, s.meta.get("severity_label", ""), s.meta.get("fault", ""))].append(s)
        for key in sorted(groups):
            lst = sorted(groups[key], key=lambda s: s.meta.get("rot_hz", 0))
            if args.per_group and len(lst) > args.per_group:
                idx = np.linspace(0, len(lst) - 1, args.per_group).round().astype(int)
                lst = [lst[i] for i in sorted(set(idx))]
            chosen += [(split, s) for s in lst]
    print(f"streaming {len(chosen)} recordings ({', '.join(args.splits)}) to {args.port}")

    cli = StreamClient(args.port)
    info = cli.info()
    if not info:
        raise SystemExit("no INFO reply - is the board connected and running firmware v2?")
    if info.get("model_version") != meta["model_version"]:
        raise SystemExit(f"device runs model {info.get('model_version')} but models/ has {meta['model_version']} - re-flash")
    print(f"device: {info.get('chip')} fw {info.get('firmware_version')} backend {info.get('backend')} "
          f"model {info.get('model_version')}")
    mon = None if args.no_laptop else MotorMonitor(backend="int8_reference")

    rows = []
    t_start = time.time()
    for i, (split, s) in enumerate(chosen):
        counts = np.rint(s.data / p.lsb_g).astype(np.int64)
        preds = cli.stream(counts, s.session_id)
        host = []
        if mon is not None:
            mon.reset()
            from src.data.dataset import make_windows

            for w in make_windows(s, p.window_length, p.hop_length):
                host.append(mon.process_window(w))
        sev_true = float(s.meta.get("severity", 0.0))
        lvl_true = true_level(s.label, sev_true)
        for j, d in enumerate(preds):
            h = host[j] if j < len(host) else {}
            rows.append({
                "split": split, "session_id": s.session_id, "label": s.label, "fault": s.meta.get("fault", ""),
                "severity_label": s.meta.get("severity_label", ""), "severity_true": sev_true,
                "rot_hz_true": s.meta.get("rot_hz", np.nan), "window": j,
                "dev_class": d["predicted_class"], "dev_conf": d["confidence"], "dev_severity": d["severity"],
                "dev_score": d["anomaly_score"], "dev_unknown": d["is_anomaly"], "dev_final": d["final_state"],
                "dev_level": d["level"], "dev_tier": d["tier"], "dev_health": d["health"], "dev_rot_hz": d["rot_hz"],
                "true_tier": TIERS[tier_of_level(lvl_true, hp)] if not s.label.startswith("ANOMALY") else "",
                "dsp_ms": d["dsp_ms"], "inference_ms": d["inference_ms"], "anomaly_ms": d["anomaly_ms"],
                "total_ms": d["total_ms"],
                "host_class": h.get("predicted_class", ""), "host_severity": h.get("severity", np.nan),
                "host_score": h.get("anomaly_score", np.nan),
            })
        el = time.time() - t_start
        print(f"  [{i + 1:3d}/{len(chosen)}] {s.session_id:42s} {s.label:15s} {len(preds):2d} windows  "
              f"last: {preds[-1]['predicted_class'] if preds else '-':12s} sev={preds[-1]['severity'] if preds else 0:.2f} "
              f"tier={preds[-1]['tier'] if preds else '-':8s}  {el / 60:4.1f} min", flush=True)
    cli.close()

    # ------------------------------------------------------------------ metrics
    known = [r for r in rows if not r["label"].startswith("ANOMALY")]
    unk = [r for r in rows if r["label"].startswith("ANOMALY")]
    ytrue = np.array([names.index(r["label"]) for r in known])
    ypred = np.array([names.index(r["dev_class"]) for r in known])
    cm = np.zeros((len(names), len(names)), int)
    for a, b in zip(ytrue, ypred):
        cm[a, b] += 1
    fault = np.array([r["label"] != "NORMAL" for r in known])
    sev_err = np.abs(np.array([r["dev_severity"] for r in known]) - np.array([r["severity_true"] for r in known]))
    tier_ok = np.array([r["dev_tier"] == r["true_tier"] for r in known])
    tier_tr = np.array([TIERS.index(r["true_tier"]) for r in known])
    tier_dv = np.array([TIERS.index(r["dev_tier"]) for r in known])
    rot_t = np.array([r["rot_hz_true"] for r in rows], float)
    rot_d = np.array([r["dev_rot_hz"] for r in rows], float)
    okr = np.isfinite(rot_t) & (rot_t > 0)
    lat = {k: np.array([r[k] for r in rows], float) for k in ("dsp_ms", "inference_ms", "anomaly_ms", "total_ms")}
    m = {
        "model_version": meta["model_version"], "device": info, "recordings": len(chosen), "windows": len(rows),
        "where": "all predictions computed ON THE ESP32 (STREAM mode); labels from the dataset",
        "class_accuracy": float(np.mean(ytrue == ypred)) if len(known) else None,
        "per_class_recall": {n: float(cm[i, i] / max(1, cm[i].sum())) for i, n in enumerate(names)},
        "confusion_matrix": {"labels": names, "matrix": cm.tolist()},
        "severity_mae_fault_windows": float(sev_err[fault].mean()) if fault.any() else None,
        "severity_mae_by_size": {},
        "tier_accuracy": float(tier_ok.mean()) if len(known) else None,
        "tier_within_one": float(np.mean(np.abs(tier_tr - tier_dv) <= 1)) if len(known) else None,
        "unknown_fault_detection_rate": float(np.mean([r["dev_unknown"] for r in unk])) if unk else None,
        "unknown_fault_not_healthy_rate": float(np.mean([r["dev_tier"] != "HEALTHY" for r in unk])) if unk else None,
        "known_false_unknown_rate": float(np.mean([r["dev_unknown"] for r in known])) if known else None,
        "rpm_within_5pct": float(np.mean(np.abs(rot_d[okr] - rot_t[okr]) <= 0.05 * rot_t[okr])) if okr.any() else None,
        "rpm_median_abs_err_hz": float(np.median(np.abs(rot_d[okr] - rot_t[okr]))) if okr.any() else None,
        "latency_ms": {k: {"mean": float(v.mean()), "p95": float(np.percentile(v, 95)), "max": float(v.max())}
                       for k, v in lat.items()},
    }
    for key in sorted({(r["label"], r["severity_label"]) for r in known if r["label"] != "NORMAL"}):
        e = [abs(r["dev_severity"] - r["severity_true"]) for r in known if (r["label"], r["severity_label"]) == key]
        pred_mean = np.mean([r["dev_severity"] for r in known if (r["label"], r["severity_label"]) == key])
        m["severity_mae_by_size"][f"{key[0]} {key[1]}"] = {"mae": float(np.mean(e)), "mean_pred": float(pred_mean),
                                                           "true": float(next(r["severity_true"] for r in known if (r["label"], r["severity_label"]) == key))}
    if not args.no_laptop:
        hc = [r for r in rows if r["host_class"]]
        m["device_vs_laptop"] = {
            "class_agreement": float(np.mean([r["host_class"] == r["dev_class"] for r in hc])),
            "max_abs_severity_diff": float(np.nanmax([abs(r["host_severity"] - r["dev_severity"]) for r in hc])),
            "max_abs_score_diff": float(np.nanmax([abs(r["host_score"] - r["dev_score"]) for r in hc])),
        }
    out = REPORTS_DIR / "metrics"
    write_json(out / "device_eval.json", m)
    with (out / "device_predictions.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = ["# On-device (ESP32) evaluation - hardware-in-the-loop", "",
          f"Model `{meta['model_version']}` on {info.get('chip')} ({info.get('backend')}), firmware {info.get('firmware_version')}.",
          "Every number below was computed **on the ESP32** from streamed recordings it never saw in training.", "",
          f"* recordings: {len(chosen)}  windows: {len(rows)}",
          f"* class accuracy (known conditions): **{m['class_accuracy']:.3f}**" if m["class_accuracy"] is not None else "",
          f"* severity MAE on fault windows: **{m['severity_mae_fault_windows']:.3f}** (fraction of the largest fault size)"
          if m["severity_mae_fault_windows"] is not None else "",
          f"* tier accuracy: **{m['tier_accuracy']:.3f}** (within one tier: {m['tier_within_one']:.3f})" if m["tier_accuracy"] is not None else "",
          f"* unseen bearing faults flagged UNKNOWN: **{m['unknown_fault_detection_rate']:.3f}**, not HEALTHY: {m['unknown_fault_not_healthy_rate']:.3f}"
          if m["unknown_fault_detection_rate"] is not None else "",
          f"* known conditions wrongly flagged UNKNOWN: {m['known_false_unknown_rate']:.3f}" if m["known_false_unknown_rate"] is not None else "",
          f"* shaft speed within 5 % of tachometer: {m['rpm_within_5pct']:.3f} (median error {m['rpm_median_abs_err_hz']:.2f} Hz)"
          if m["rpm_within_5pct"] is not None else "",
          f"* on-device latency per window: total {m['latency_ms']['total_ms']['mean']:.2f} ms mean / "
          f"{m['latency_ms']['total_ms']['p95']:.2f} ms p95 (DSP {m['latency_ms']['dsp_ms']['mean']:.2f}, "
          f"INT8 model {m['latency_ms']['inference_ms']['mean']:.3f}, K-means {m['latency_ms']['anomaly_ms']['mean']:.3f})", ""]
    if "device_vs_laptop" in m:
        d = m["device_vs_laptop"]
        md.append(f"* device vs laptop (same INT8 model): class agreement {d['class_agreement']:.4f}, "
                  f"max severity diff {d['max_abs_severity_diff']:.4f}, max score diff {d['max_abs_score_diff']:.4f}")
    md += ["", "## Confusion matrix (rows = true, columns = device)", "",
           "| true \\ pred | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    md += [f"| {n} | " + " | ".join(str(v) for v in cm[i]) + " |" for i, n in enumerate(names)]
    md += ["", "## Severity by fault size", "", "| condition | true | device mean | MAE |", "|---|---|---|---|"]
    md += [f"| {k} | {v['true']:.2f} | {v['mean_pred']:.2f} | {v['mae']:.3f} |" for k, v in m["severity_mae_by_size"].items()]
    (out / "device_eval.md").write_text("\n".join(x for x in md if x is not None) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md[4:14]))
    print(f"\nwrote {out / 'device_eval.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
