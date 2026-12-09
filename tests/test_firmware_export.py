"""Exported firmware headers are consistent with the trained artifacts."""
import re

import numpy as np
import pytest

from conftest import needs_models
from src.config import FIRMWARE_DIR, MODELS_DIR, read_json

pytestmark = needs_models
HDR = FIRMWARE_DIR / "include" / "model"


def _text(name):
    path = HDR / name
    if not path.exists():
        pytest.skip(f"{name} not exported - run scripts/export_firmware.py")
    return path.read_text(encoding="utf-8")


def _float_array(text, name):
    m = re.search(rf"{name}\[[^\]]*\]\s*=\s*\{{(.*?)\}};", text, re.S)
    assert m, name
    return np.array([float(v.strip().rstrip("f")) for v in m.group(1).replace("\n", " ").split(",") if v.strip()])


def _scalar(text, name):
    m = re.search(rf"{name}\s*=\s*([-0-9.eE+]+)f?;", text)
    assert m, name
    return float(m.group(1))


def test_model_bytes_identical():
    t = _text("model_data.h")
    body = re.search(r"g_model_data\[\]\s*=\s*\{(.*?)\};", t, re.S).group(1)
    data = bytes(int(v, 16) for v in re.findall(r"0x([0-9a-f]{2})", body))
    assert data == (MODELS_DIR / "classifier_int8.tflite").read_bytes()
    assert "alignas(16)" in t


def test_params_match_artifacts():
    t = _text("model_params.h")
    meta = read_json(MODELS_DIR / "metadata.json")
    pre = read_json(MODELS_DIR / "preprocessing.json")
    an = read_json(MODELS_DIR / "anomaly_model.json")
    assert f'kModelVersion[] = "{meta["model_version"]}"' in t
    assert int(_scalar(t, "kNumFeatures")) == meta["num_features"]
    assert int(_scalar(t, "kWindowLength")) == pre["dsp"]["window_length"]
    assert int(_scalar(t, "kMinBin")) == pre["dsp"]["min_bin"]
    assert _scalar(t, "kAnomalyThreshold") == pytest.approx(an["threshold"], rel=1e-6)
    assert np.allclose(_float_array(t, "kFeatureMean"), pre["scaler"]["mean"], rtol=1e-6, atol=1e-9)
    assert np.allclose(_float_array(t, "kFeatureStd"), pre["scaler"]["std"], rtol=1e-6)
    assert list(_float_array(t, "kBandStart").astype(int)) == [b[0] for b in pre["dsp"]["band_bins"]]
    assert list(_float_array(t, "kBandEnd").astype(int)) == [b[1] for b in pre["dsp"]["band_bins"]]
    for name in meta["class_names"]:
        assert f'"{name}"' in t
    assert _scalar(t, "kInputScale") == pytest.approx(meta["tflite"]["int8"]["input_scale"], rel=1e-6)
    assert int(_scalar(t, "kInputZeroPoint")) == meta["tflite"]["int8"]["input_zero_point"]


def test_golden_vectors_present():
    t = _text("golden_vectors.h")
    info = read_json(MODELS_DIR / "firmware_export.json")
    assert int(_scalar(t, "kNumVectors")) == len(info["golden_vectors"]) >= 4
    labels = {g["label"] for g in info["golden_vectors"]}
    assert "NORMAL" in labels and any(l.startswith("ANOMALY") for l in labels)
    assert len(labels - {"NORMAL"} - {l for l in labels if l.startswith("ANOMALY")}) >= 1  # a known fault


def test_pins_centralised():
    cfg = (FIRMWARE_DIR / "include" / "app_config.h").read_text()
    expected = {"PIN_ADXL_SCK": 12, "PIN_ADXL_MOSI": 11, "PIN_ADXL_MISO": 13, "PIN_ADXL_CS": 10,
                "PIN_OLED_SDA": 8, "PIN_OLED_SCL": 9, "PIN_LED_GREEN": 4, "PIN_LED_RED": 5}
    for k, v in expected.items():
        assert re.search(rf"#define {k} {v}\b", cfg), k
    for src in (FIRMWARE_DIR / "src").glob("*.cpp"):
        body = src.read_text()
        assert not re.search(r"pinMode\(\s*\d+", body), f"hard-coded pin number in {src.name}"
