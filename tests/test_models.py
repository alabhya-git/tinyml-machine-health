"""Model, quantisation, anomaly and metadata tests (need trained artifacts)."""
import hashlib

import numpy as np
import pytest

from conftest import needs_models
from src.anomaly.kmeans import FeatureScaler, KMeansAnomalyDetector
from src.config import MODELS_DIR, DspParams, read_json

pytestmark = needs_models


@pytest.fixture(scope="module")
def art():
    from src.models.int8_reference import Int8MLP
    from src.models.tflite_utils import TFLiteClassifier

    meta = read_json(MODELS_DIR / "metadata.json")
    pre = read_json(MODELS_DIR / "preprocessing.json")
    i8b = (MODELS_DIR / "classifier_int8.tflite").read_bytes()
    return {
        "meta": meta, "pre": pre, "i8_bytes": i8b,
        "i8": TFLiteClassifier(i8b),
        "f32": TFLiteClassifier.from_file(MODELS_DIR / "classifier_float32.tflite"),
        "ref": Int8MLP.from_tflite(i8b),
        "scaler": FeatureScaler.from_dict(pre["scaler"]),
        "det": KMeansAnomalyDetector.from_dict(read_json(MODELS_DIR / "anomaly_model.json")),
        "dsp": DspParams.from_dict(pre["dsp"]),
    }


@pytest.fixture(scope="module")
def z_samples(art):
    rng = np.random.default_rng(0)
    return rng.normal(0, 1.2, (300, art["dsp"].num_features))


def test_metadata_consistency(art, cfg):
    m, p = art["meta"], art["pre"]
    assert m["num_features"] == len(p["dsp"]["feature_names"]) == len(p["scaler"]["mean"])
    assert m["feature_names"] == p["dsp"]["feature_names"]
    assert m["class_names"] == cfg["classes"]["sets"][m["class_set"]]
    assert m["tflite"]["int8"]["sha256"] == hashlib.sha256(art["i8_bytes"]).hexdigest()
    bundle = hashlib.sha256(art["i8_bytes"] + (MODELS_DIR / "preprocessing.json").read_bytes()
                            + (MODELS_DIR / "anomaly_model.json").read_bytes()).hexdigest()
    assert m["model_version"].endswith(bundle[:8]), "model_version must cover model + scaler + anomaly model"
    # preprocessing must match the current config (stale model detection)
    assert DspParams.from_config(cfg) == art["dsp"], "config changed since training - rerun run_pipeline.py"


def test_model_shapes(art):
    F, C = art["dsp"].num_features, len(art["meta"]["class_names"])
    for k in ("i8", "f32"):
        assert list(art[k].inp["shape"]) == [1, F]
        assert list(art[k].out["shape"]) == [1, C + 1]  # multi-task head: logits | 10*severity


def test_int8_io_and_ops(art):
    m = art["i8"]
    assert m.is_int8 and m.out["dtype"] == np.int8
    assert set(m.op_names()) == {"FULLY_CONNECTED"}  # softmax + severity split happen in C on the device
    # ESP32 TFLM (CMSIS-NN) FULLY_CONNECTED supports per-TENSOR weight scales only
    assert not any(l["per_channel"] for l in art["ref"].describe())
    q = art["meta"]["tflite"]["int8"]
    assert q["input_scale"] == pytest.approx(m.in_scale) and q["input_zero_point"] == m.in_zp
    assert art["i8"].size_bytes < art["f32"].size_bytes


def _split(art, head):
    from src.models.classifier import split_head

    return split_head(head, len(art["meta"]["class_names"]))


def test_float32_inference_valid(art, z_samples):
    p, s = _split(art, art["f32"].predict_head(z_samples[:50]))
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5) and np.all(p >= 0)
    assert np.all((s >= 0) & (s <= 1))


def test_int8_inference_close_to_float(art, z_samples):
    p8, s8 = _split(art, art["i8"].predict_head(z_samples))
    p32, s32 = _split(art, art["f32"].predict_head(z_samples))
    assert np.mean(np.argmax(p8, 1) == np.argmax(p32, 1)) > 0.95
    assert np.mean(np.abs(p8 - p32)) < 0.03
    assert np.mean(np.abs(s8 - s32)) < 0.03


def test_quantization_scaling_roundtrip(art):
    m = art["i8"]
    z = np.array([0.0, 1.0, -1.0, 100.0, -100.0] + [0.0] * (art["dsp"].num_features - 5))
    q = m.quantize_input(z)
    assert q.dtype == np.int8
    assert q[0] == np.clip(m.in_zp, -128, 127)
    assert q[3] == 127 and q[4] == -128  # saturation, never wrap-around
    deq = (q[1].astype(float) - m.in_zp) * m.in_scale
    assert abs(deq - 1.0) <= m.in_scale / 2 + 1e-9


def _tflite_logits(art, z_samples, ref):
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_content=art["i8_bytes"], experimental_preserve_all_tensors=True,
                                 experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    interp.allocate_tensors()
    ops = interp._get_ops_details()
    sm = [op for op in ops if op["op_name"] == "SOFTMAX"]
    logits_idx = sm[0]["inputs"][0] if sm else interp.get_output_details()[0]["index"]
    inp = interp.get_input_details()[0]["index"]
    out = []
    for z in z_samples:
        interp.set_tensor(inp, ref.quantize_input(z)[None, :])
        interp.invoke()
        out.append(interp.get_tensor(logits_idx)[0].copy())
    return np.array(out)


def test_single_rounding_engine_bit_exact_vs_desktop_tflite(art, z_samples):
    """Proves weights/multipliers/zero-points are extracted and interpreted exactly."""
    from src.models.int8_reference import Int8MLP

    ref = Int8MLP.from_tflite(art["i8_bytes"], rounding="single")
    tfl = _tflite_logits(art, z_samples, ref)
    mine = ref.logits_q(ref.quantize_input(z_samples))
    assert np.array_equal(tfl, mine)


def test_double_rounding_engine_matches_within_one_lsb(art, z_samples):
    """Firmware/TFLM rounding: tiny intermediate differences, same decisions."""
    ref = art["ref"]  # default "double" == TFLM + CMSIS-NN on the ESP32
    tfl = _tflite_logits(art, z_samples, ref)
    mine = ref.logits_q(ref.quantize_input(z_samples))
    assert np.max(np.abs(tfl.astype(int) - mine.astype(int))) <= 2
    assert np.mean(np.argmax(tfl, 1) == np.argmax(mine, 1)) >= 0.98


def test_anomaly_scoring(art):
    det = art["det"]
    c = det.centroids[0]
    assert det.score(c) == pytest.approx(0.0, abs=1e-9)
    far = c + 100.0
    assert det.score(far) > det.threshold and det.is_anomaly(far[None])[0]
    batch = np.vstack([c, far])
    assert np.allclose(det.score(batch), [det.score(c), det.score(far)])
    assert np.isfinite(det.threshold) and det.threshold > 0


def test_scaler_roundtrip(art):
    s = art["scaler"]
    x = s.mean + 2 * s.std
    assert np.allclose(s.transform(x), 2.0)
    assert np.all(s.std > 0)
