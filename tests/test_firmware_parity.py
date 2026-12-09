"""Compile the firmware's portable C++ (lib/motor_dsp) on the host and check it
against the Python reference on real windows. This is the preprocessing-parity
guarantee between training and the ESP32.

Needs a host C++ compiler (g++ on PATH or C:/MinGW/bin/g++.exe); skipped otherwise.
"""
import json
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import needs_models
from src.anomaly.kmeans import FeatureScaler, KMeansAnomalyDetector
from src.config import DATA_DIR, FIRMWARE_DIR, MODELS_DIR, DspParams, read_json
from src.dsp.features import counts_to_g, extract_features, g_to_counts
from src.inference.pipeline import DecisionSmoother

pytestmark = needs_models


def find_gxx():
    for cand in (shutil.which("g++"), "C:/MinGW/bin/g++.exe", "C:/msys64/mingw64/bin/g++.exe",
                 "C:/msys64/ucrt64/bin/g++.exe"):
        if cand and Path(cand).exists():
            return cand
    return None


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    gxx = find_gxx()
    if not gxx:
        pytest.skip("no host C++ compiler found (install MinGW-w64 / MSYS2 g++)")
    out = tmp_path_factory.mktemp("host") / "parity_host.exe"
    src = sorted(str(p) for p in (FIRMWARE_DIR / "lib" / "motor_dsp" / "src").glob("*.cpp"))
    cmd = [gxx, "-std=c++11", "-O2", "-msse2", "-mfpmath=sse", "-Wall",
           "-I", str(FIRMWARE_DIR / "include" / "model"), "-I", str(FIRMWARE_DIR / "lib" / "motor_dsp" / "src"),
           str(FIRMWARE_DIR / "test" / "host" / "parity_main.cpp"), *src, "-o", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"host compile failed:\n{res.stderr}"
    return out


@pytest.fixture(scope="module")
def ctx():
    pre = read_json(MODELS_DIR / "preprocessing.json")
    from src.models.int8_reference import Int8MLP

    return {
        "dsp": DspParams.from_dict(pre["dsp"]),
        "scaler": FeatureScaler.from_dict(pre["scaler"]),
        "det": KMeansAnomalyDetector.from_dict(read_json(MODELS_DIR / "anomaly_model.json")),
        "ref": Int8MLP.from_tflite((MODELS_DIR / "classifier_int8.tflite").read_bytes()),
        "meta": read_json(MODELS_DIR / "metadata.json"),
        "tol": read_json(MODELS_DIR / "firmware_export.json")["tolerances"],
    }


def test_selftest_golden_vectors(harness):
    res = subprocess.run([str(harness), "selftest"], capture_output=True, text=True)
    report = json.loads(res.stdout)
    assert report["pass"], json.dumps(report, indent=1)
    assert report["model_version"] == read_json(MODELS_DIR / "metadata.json")["model_version"]


def _windows(ctx, max_per_session=3, max_sessions=60):
    from src.config import load_config
    from src.data.dataset import make_windows
    from src.data.processed import load_for_model

    ids = ctx["meta"]["dataset"]["session_ids"]
    want = ids.get("test", []) + ids.get("reserved", [])
    try:
        sessions = load_for_model(load_config(), ctx["meta"], ctx["dsp"])
    except FileNotFoundError:
        pytest.skip("training data not available")
    chosen = [sessions[i] for i in want if i in sessions]
    if not chosen:
        pytest.skip("held-out sessions not found")
    chosen = [chosen[i] for i in np.linspace(0, len(chosen) - 1, min(max_sessions, len(chosen))).astype(int)]
    p = ctx["dsp"]
    out = []
    for s in chosen:
        w = make_windows(s, p.window_length, p.hop_length)
        for i in np.linspace(0, len(w) - 1, min(max_per_session, len(w))).astype(int):
            out.append(g_to_counts(w[i], p))
    return np.stack(out)


def test_batch_parity_against_python(harness, ctx, tmp_path):
    p = ctx["dsp"]
    counts = _windows(ctx)
    n, N, F = len(counts), p.window_length, p.num_features
    C = len(ctx["meta"]["class_names"])
    O = ctx["ref"].layers[-1].weights.shape[0]
    fin, fout = tmp_path / "in.bin", tmp_path / "out.bin"
    with open(fin, "wb") as fh:
        fh.write(struct.pack("<i", n))
        fh.write(counts.astype("<i2").tobytes())
    res = subprocess.run([str(harness), "batch", str(fin), str(fout)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    rec = np.dtype([("f", "<f4", F), ("z", "<f4", F), ("a", "<f4"), ("q", "i1", F), ("l", "i1", O), ("p", "<f4", C),
                    ("s", "<f4")])
    cpp = np.fromfile(fout, dtype=rec)
    assert len(cpp) == n

    py_f = extract_features(counts_to_g(counts, p), p)
    py_z = ctx["scaler"].transform(py_f)
    py_q = ctx["ref"].quantize_input(py_z)
    tol = ctx["tol"]
    err = np.abs(cpp["f"] - py_f)
    bad = err > tol["feature_abs"] + tol["feature_rel"] * np.abs(py_f)
    assert bad.mean() < 0.002, f"feature parity failures: {np.argwhere(bad)[:10]} max err {err.max()}"
    assert np.max(np.abs(cpp["q"].astype(int) - py_q.astype(int))) <= 1
    same_q = np.all(cpp["q"] == py_q, axis=1)
    assert same_q.mean() > 0.95
    py_logits = ctx["ref"].logits_q(py_q)
    assert np.array_equal(cpp["l"][same_q], py_logits[same_q]), "C++ INT8 engine not bit-exact"
    assert np.max(np.abs(cpp["a"] - ctx["det"].score(py_z))) < tol["anomaly_abs"]
    from src.models.classifier import split_head

    py_p, py_s = split_head(ctx["ref"].predict_head(py_z), C)
    agree = np.mean(np.argmax(cpp["p"], 1) == np.argmax(py_p, 1))
    assert agree >= 0.99
    assert np.max(np.abs(cpp["s"][same_q] - py_s[same_q])) < 1e-4, "severity head differs"
    print(f"\n  {n} windows: max feature err {err.max():.2e}, exact int8 inputs {same_q.mean():.3f}, "
          f"decision agreement {agree:.3f}")


@pytest.mark.parametrize("seq", [
    [0, 0, 0, 1, 1, 1],
    [1, 4, 1, 4, 4, 2, 3, 2],
    [2, 3, 1, 0, 0],
    [4],
    [0, 1, 0, 1, 2, 2, 2, 3, 3, 1],
])
def test_decision_smoother_parity(harness, seq):
    res = subprocess.run([str(harness), "smooth", ",".join(map(str, seq))], capture_output=True, text=True)
    cpp = [int(v) for v in res.stdout.strip().split(",")]
    sm = DecisionSmoother(*(lambda d: (d["smoothing_window"], d["min_votes"]))(read_json(MODELS_DIR / "metadata.json")["decision"]))
    assert cpp == [int(sm.update(str(s))) for s in seq]


def test_health_tracker_parity(harness):
    """C++ health.cpp == src/inference/health.py on a scripted sequence (levels, EMA, hysteresis, unknown)."""
    from src.inference.health import HealthParams, HealthTracker, instantaneous_level

    meta = read_json(MODELS_DIR / "metadata.json")
    thr = KMeansAnomalyDetector.from_dict(read_json(MODELS_DIR / "anomaly_model.json")).threshold
    normal = meta["normal_class_index"]
    other = (normal + 1) % len(meta["class_names"])
    steps = [(normal, 0.0, 0.3 * thr), (other, 0.2, 0.5 * thr), (other, 0.5, 0.6 * thr), (other, 0.9, 0.7 * thr),
             (other, 0.9, 0.7 * thr), (normal, 0.0, 0.5 * thr), (normal, 0.0, 0.4 * thr), (normal, 0.0, 1.3 * thr),
             (normal, 0.0, 2.6 * thr), (other, 0.38, 0.5 * thr), (other, 0.36, 0.5 * thr), (normal, 0.0, 0.2 * thr)]
    arg = ",".join(f"{a}:{b:.6f}:{c:.6f}" for a, b, c in steps)
    res = subprocess.run([str(harness), "health", arg], capture_output=True, text=True)
    cpp = [line.split(",") for line in res.stdout.strip().splitlines()]
    hp = HealthParams.from_dict(meta.get("health"))
    ht = HealthTracker(hp)
    for (a, b, c), row in zip(steps, cpp):
        lvl, unk = instantaneous_level(a, normal, float(f"{b:.6f}"), float(np.float32(float(f"{c:.6f}"))), thr, hp)
        r = ht.update(lvl)
        assert abs(float(row[0]) - lvl) < 1e-4
        assert abs(float(row[1]) - r["level_smoothed"]) < 1e-4
        assert int(row[2]) == r["health"] and int(row[3]) == r["tier_index"] and int(row[4]) == int(unk)
