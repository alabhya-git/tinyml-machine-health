"""Train the classifier + fit the anomaly detector (leakage-free, reproducible).

    python scripts/train.py                                  # MaFaulDa (config data.default), class set "machine"
    python scripts/train.py --data data/synthetic/sessions --class-set four_class   # old synthetic demo
    python scripts/train.py --data data/recorded --class-set reduced

Pipeline
  1. load sessions, validate format + sample rate against config
  2. split WHOLE SESSIONS (stratified) -> train / val / test ; reserved anomalies apart
  3. window each split independently, extract features (src/dsp/features.py)
  4. fit scaler on TRAIN only
  5. train the multi-task MLP (class logits + severity) with early stopping on VAL loss
  6. K-means on TRAIN features, threshold = percentile of VAL known distances
  7. export preprocessing.json, anomaly_model.json, metadata.json, classifier.keras
Then run scripts/quantize.py, scripts/evaluate.py, scripts/export_firmware.py
(or simply scripts/run_pipeline.py).
"""
from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import _common  # noqa: F401
import numpy as np

from src.anomaly.kmeans import FeatureScaler, KMeansAnomalyDetector
from src.config import DATA_DIR, MODELS_DIR, REPORTS_DIR, DspParams, class_names, load_config, write_json
from src.data.processed import build_feature_sets, encode, save_feature_sets
from src.metrics import anomaly_metrics


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=[str(DATA_DIR.parent / d) for d in cfg.get("data", {}).get(
        "default", ["data/synthetic/sessions"])])
    ap.add_argument("--class-set", default=cfg["classes"]["active_set"], choices=list(cfg["classes"]["sets"]))
    ap.add_argument("--models-dir", default=str(MODELS_DIR))
    ap.add_argument("--epochs", type=int, default=cfg["model"]["max_epochs"])
    ap.add_argument("--verbose", type=int, default=0)
    args = ap.parse_args()

    from src.models.classifier import build_multitask, multitask_targets, set_seeds, split_head, train_multitask

    t0 = time.time()
    p = DspParams.from_config(cfg)
    names = class_names(cfg, args.class_set)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    _common.banner(f"1-3. Dataset -> session split -> windows -> features  [{args.class_set}]")
    fs = build_feature_sets(cfg, args.data, args.class_set, p)
    save_feature_sets(fs, args.class_set)
    for split in ("train", "val", "test"):
        missing = set(names) - set(fs[f"y_{split}"].tolist())
        if missing:
            raise SystemExit(f"split '{split}' has no windows for classes {missing}; record more sessions")

    xtr, xva, xte = fs["X_train"], fs["X_val"], fs["X_test"]
    ytr, yva, yte = (encode(fs[f"y_{s}"], names) for s in ("train", "val", "test"))

    _common.banner("4. Feature scaler (fit on TRAIN only)")
    scaler = FeatureScaler.fit(xtr)
    ztr, zva, zte = scaler.transform(xtr), scaler.transform(xva), scaler.transform(xte)
    zres = scaler.transform(fs["X_reserved"]) if len(fs["X_reserved"]) else np.zeros((0, p.num_features))
    print(f"  {p.num_features} features, train mean|z| = {np.abs(ztr.mean(0)).max():.2e}")

    _common.banner("5. Multi-task classifier training (class + severity)")
    mc = cfg["model"]
    set_seeds(mc["seed"])
    normal_idx = names.index("NORMAL") if "NORMAL" in names else -1
    counts = np.bincount(ytr, minlength=len(names)).astype(float)
    cw = {i: (len(ytr) / (len(counts) * c)) if c else 0.0 for i, c in enumerate(counts)}
    ttr = multitask_targets(ytr, fs["sev_train"], len(names), normal_idx, cw)
    tva = multitask_targets(yva, fs["sev_val"], len(names), normal_idx, None)
    model = build_multitask(p.num_features, len(names), mc["hidden_units"], mc["dropout"], mc["l2"],
                            mc["learning_rate"], mc.get("severity_weight", 0.5))
    model.summary(print_fn=lambda s: print("  " + s))
    hist = train_multitask(model, ztr, ttr, zva, tva, args.epochs, mc["batch_size"], mc["patience"], verbose=args.verbose)
    best = int(np.argmin(hist["val_loss"]))
    print(f"  epochs run: {len(hist['loss'])}, best epoch {best + 1}: val_loss={hist['val_loss'][best]:.4f} "
          f"val_acc={hist['val_accuracy'][best]:.4f} val_sev_mae={hist['val_severity_mae'][best]:.4f}")
    model.save(models_dir / "classifier.keras")
    pr_te, sev_te = split_head(model.predict(zte.astype(np.float32), verbose=0), len(names))
    te_acc = float(np.mean(np.argmax(pr_te, axis=1) == yte))
    fault = yte != normal_idx
    te_mae = float(np.mean(np.abs(sev_te[fault] - fs["sev_test"][fault]))) if fault.any() else float("nan")
    print(f"  float (Keras) test accuracy: {te_acc:.4f}   severity MAE on fault windows: {te_mae:.4f}  (held-out sessions)")

    _common.banner("6. K-means anomaly detector")
    ac = cfg["anomaly"]
    det = KMeansAnomalyDetector.fit(ztr, ac["n_clusters"], ac["seed"])
    thr = det.calibrate(zva, ac["threshold_percentile"])
    am = anomaly_metrics(det.score(zte), det.score(zres) if len(zres) else np.zeros(0), thr)
    print(f"  K={det.centroids.shape[0]}  threshold={thr:.3f} ({ac['threshold_percentile']}th pct of val known)")
    print(f"  test known FPR={am['false_positive_rate_known']:.3f}  reserved-anomaly detection={am['detection_rate_reserved']:.3f}")

    _common.banner("7. Export artifacts")
    trained_on = ",".join(fs["sources"])
    preprocessing = {
        "format_version": 1,
        "description": "Feature contract shared by Python training, laptop inference and ESP32 firmware",
        "input": {"units": cfg["signal"]["units"], "axes": cfg["signal"]["axes"],
                  "sensor": cfg["sensor"]["model"], "range_g": cfg["sensor"]["range_g"]},
        "dsp": p.to_dict(),
        "scaler": scaler.to_dict(),
    }
    write_json(models_dir / "preprocessing.json", preprocessing)
    write_json(models_dir / "anomaly_model.json", det.to_dict())
    meta = {
        "project": cfg["project"]["name"],
        "project_version": cfg["project"]["version"],
        "model_version": f"{cfg['project']['version']}+{args.class_set}.untagged",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "class_set": args.class_set,
        "class_names": names,
        "unknown_state_name": cfg["classes"]["unknown_state_name"],
        "off_class_index": names.index("OFF") if "OFF" in names else -1,
        "normal_class_index": names.index("NORMAL") if "NORMAL" in names else -1,
        "num_features": p.num_features,
        "feature_names": list(p.feature_names),
        "trained_on_sources": trained_on,
        "synthetic_only": trained_on == "synthetic",
        "dataset": {
            "paths": args.data,
            "session_ids": fs["session_ids"],
            "windows": {s: int(len(fs[f"y_{s}"])) for s in ("train", "val", "test", "reserved")},
        },
        "training": {
            "architecture": f"Dense({mc['hidden_units'][0]},relu)-Dropout({mc['dropout']})-"
                            + "-".join(f"Dense({u},relu)" for u in mc["hidden_units"][1:])
                            + f"-Dense({len(names)}+1) multi-task head [class logits | 10*severity]",
            "multitask": True,
            "severity_scale": 10.0,
            "severity_definition": "fraction of the largest fault size in the training data "
                                   "(imbalance 35 g, horizontal misalignment 2.0 mm, vertical 1.90 mm)",
            "float_test_accuracy": te_acc,
            "float_test_severity_mae": te_mae,
            "params": int(model.count_params()),
            "epochs_run": len(hist["loss"]),
            "best_epoch": best + 1,
            "best_val_loss": float(hist["val_loss"][best]),
            "best_val_accuracy": float(hist["val_accuracy"][best]),
            "best_val_severity_mae": float(hist["val_severity_mae"][best]),
            "seed": mc["seed"],
        },
        "anomaly": {"n_clusters": int(det.centroids.shape[0]), "threshold": thr,
                    "percentile": ac["threshold_percentile"]},
        "decision": cfg["decision"],
        "health": cfg.get("health", {}),
        "learn": cfg.get("learn", {}),
        "warnings": (["Model trained on SIMULATED data only - it is NOT validated on the physical fan. "
                      "Record ADXL345 data and retrain before hardware deployment."]
                     if trained_on == "synthetic" else []),
    }
    if any(src_ == "mafaulda" for src_ in fs["sources"]):
        meta["warnings"].append("MaFaulDa accelerometer units are undocumented; 1 unit is taken as 1 g. "
                                "Absolute g values on MaFaulDa streams are not comparable with ISO limits.")
    write_json(models_dir / "metadata.json", meta)
    write_json(REPORTS_DIR / "metrics" / "training_history.json",
               {k: [float(v) for v in vals] for k, vals in hist.items()})
    write_json(REPORTS_DIR / "metrics" / "anomaly_training_summary.json", am)
    print(f"  wrote {models_dir}/classifier.keras, preprocessing.json, anomaly_model.json, metadata.json")
    print(f"\nDone in {time.time() - t0:.1f} s. Next: python scripts/quantize.py")


if __name__ == "__main__":
    main()
