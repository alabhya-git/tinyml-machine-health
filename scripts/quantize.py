"""Convert the trained Keras classifier to float32 and full-integer INT8 TFLite.

    python scripts/quantize.py [--class-set four_class]

* representative (calibration) data = standardised TRAINING features only
* INT8 model has int8 input AND int8 output (no float ops on device)
* verifies the op set is TFLite-Micro compatible (FULLY_CONNECTED [+ SOFTMAX for legacy models])
* multi-task head: accuracy from softmax(head[:K]), severity MAE from head[K] / 10
* stamps models/metadata.json with sizes, hashes, quantisation parameters and
  the model_version string that the firmware reports in its telemetry
  (hash of the INT8 model + preprocessing.json + anomaly_model.json)
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import _common  # noqa: F401
import numpy as np

from src.anomaly.kmeans import FeatureScaler
from src.config import MODELS_DIR, REPORTS_DIR, load_config, read_json, write_json
from src.data.processed import encode, load_feature_sets

ALLOWED_OPS = {"FULLY_CONNECTED", "SOFTMAX"}


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default=str(MODELS_DIR))
    args = ap.parse_args()

    import tensorflow as tf

    from src.models.classifier import split_head
    from src.models.int8_reference import Int8MLP
    from src.models.tflite_utils import TFLiteClassifier, convert_float32, convert_int8

    mdir = Path(args.models_dir)
    meta = read_json(mdir / "metadata.json")
    pre = read_json(mdir / "preprocessing.json")
    names = meta["class_names"]
    fs = load_feature_sets(meta["class_set"])
    scaler = FeatureScaler.from_dict(pre["scaler"])
    ztr, zte = scaler.transform(fs["X_train"]), scaler.transform(fs["X_test"])
    yte = encode(fs["y_test"], names)
    K = len(names)
    sev_true = fs["sev_test"]
    fault = yte != (names.index("NORMAL") if "NORMAL" in names else -1)

    _common.banner("Float32 + INT8 TFLite conversion")
    model = tf.keras.models.load_model(mdir / "classifier.keras", compile=False)
    f32 = convert_float32(model)
    i8 = convert_int8(model, ztr, seed=cfg["model"]["seed"])
    (mdir / "classifier_float32.tflite").write_bytes(f32)
    (mdir / "classifier_int8.tflite").write_bytes(i8)

    m32, m8 = TFLiteClassifier(f32), TFLiteClassifier(i8)
    ops = m8.op_names()
    bad = set(ops) - ALLOWED_OPS
    if bad:
        raise SystemExit(f"INT8 model contains ops not in the firmware op resolver: {bad}")
    if not m8.is_int8 or m8.out["dtype"] != np.int8:
        raise SystemExit("INT8 model does not have int8 input/output")
    outs = {"keras_float": model.predict(zte.astype(np.float32), verbose=0),
            "tflite_float32": m32.predict_head(zte), "tflite_int8": m8.predict_head(zte)}
    acc, sev_mae = {}, {}
    for k_, head in outs.items():
        pr, sv = split_head(head, K)
        acc[k_] = float(np.mean(np.argmax(pr, 1) == yte))
        sev_mae[k_] = float(np.mean(np.abs(sv[fault] - sev_true[fault]))) if fault.any() else float("nan")
    ref = Int8MLP.from_tflite(i8)
    if any(l["per_channel"] for l in ref.describe()):
        raise SystemExit("INT8 model has per-channel FULLY_CONNECTED weights; the ESP32 TFLM kernel only supports "
                         "per-tensor (see convert_int8)")
    ref_pr, ref_sv = split_head(ref.predict_head(zte), K)
    tfl_pr, tfl_sv = split_head(outs["tflite_int8"], K)
    agree = float(np.mean(np.argmax(ref_pr, 1) == np.argmax(tfl_pr, 1)))
    sev_agree = float(np.max(np.abs(ref_sv - tfl_sv)))
    sha = hashlib.sha256(i8).hexdigest()
    # version tag covers EVERYTHING the device computes with: network + scaler/DSP + anomaly model
    bundle = hashlib.sha256(i8 + (mdir / "preprocessing.json").read_bytes() + (mdir / "anomaly_model.json").read_bytes())
    version = f"{meta['project_version']}+{meta['class_set']}.{bundle.hexdigest()[:8]}"
    print(f"  ops: {ops}")
    print(f"  float32: {len(f32):6d} B   int8: {len(i8):6d} B   ({len(i8) / len(f32):.0%} of float32)")
    print(f"  input  scale={m8.in_scale:.6f} zp={m8.in_zp}   output scale={m8.out_scale:.6f} zp={m8.out_zp}")
    print(f"  test accuracy  keras={acc['keras_float']:.4f}  f32={acc['tflite_float32']:.4f}  int8={acc['tflite_int8']:.4f}")
    print(f"  severity MAE   keras={sev_mae['keras_float']:.4f}  f32={sev_mae['tflite_float32']:.4f}  int8={sev_mae['tflite_int8']:.4f}")
    print(f"  INT8 reference engine vs TFLite: argmax agreement {agree:.4f}, max |severity diff| {sev_agree:.4f}")
    print(f"  model_version = {version}")

    meta["model_version"] = version
    meta["tflite"] = {
        "runtime_host": m8.runtime,
        "float32": {"file": "classifier_float32.tflite", "size_bytes": len(f32),
                    "sha256": hashlib.sha256(f32).hexdigest()},
        "int8": {
            "file": "classifier_int8.tflite", "size_bytes": len(i8), "sha256": sha,
            "ops": ops,
            "input_scale": float(m8.in_scale), "input_zero_point": int(m8.in_zp),
            "output_scale": float(m8.out_scale), "output_zero_point": int(m8.out_zp),
            "calibration": f"{min(500, len(ztr))} standardised TRAIN windows",
            "layers": ref.describe(),
        },
        "quick_test_accuracy": acc,
        "quick_test_severity_mae": sev_mae,
        "num_outputs": int(m8.out["shape"][-1]),
        "int8_reference_engine_agreement": agree,
    }
    write_json(mdir / "metadata.json", meta)
    write_json(REPORTS_DIR / "metrics" / "quantization_summary.json",
               {"model_version": version, "sizes_bytes": {"float32": len(f32), "int8": len(i8)},
                "test_accuracy": acc, "test_severity_mae": sev_mae, "reference_engine_agreement": agree,
                "reference_engine_max_severity_diff": sev_agree})
    print("\nNext: python scripts/evaluate.py")


if __name__ == "__main__":
    main()
