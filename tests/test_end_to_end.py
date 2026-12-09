"""End-to-end on the laptop: signal -> features -> INT8 multi-task model -> anomaly -> health tier."""
import numpy as np
import pytest

from conftest import needs_models
from src.config import MODELS_DIR, load_config, read_json
from src.data.synthetic import VibrationSimulator
from src.inference.health import TIERS
from src.inference.pipeline import DecisionSmoother, MotorMonitor, StreamingWindower

pytestmark = needs_models

FIELDS = {"type", "timestamp_ms", "source", "model_version", "predicted_class", "probabilities", "confidence",
          "severity", "level", "level_smoothed", "health", "tier", "condition", "rot_hz", "top_feature",
          "anomaly_score", "anomaly_threshold", "is_anomaly", "raw_state", "final_state", "sample_rate_hz",
          "dropped_samples", "dsp_ms", "inference_ms", "total_ms", "sensor_status", "inference_location"}


@pytest.fixture(scope="module")
def monitor():
    return MotorMonitor(backend="int8")


@pytest.fixture(scope="module")
def heldout():
    """A few held-out real recordings (skips when the dataset is not downloaded)."""
    from src.config import DspParams
    from src.data.processed import load_for_model

    meta = read_json(MODELS_DIR / "metadata.json")
    pre = read_json(MODELS_DIR / "preprocessing.json")
    try:
        sessions = load_for_model(load_config(), meta, DspParams.from_dict(pre["dsp"]))
    except FileNotFoundError:
        pytest.skip("training dataset not available (scripts/fetch_mafaulda.py)")
    ids = meta["dataset"]["session_ids"]
    out = {}
    for sid in ids["test"] + ids.get("reserved", []):
        s = sessions.get(sid)
        if s is not None:
            out.setdefault(s.label, []).append(s)
    return out


@pytest.mark.parametrize("cond", ["NORMAL", "IMBALANCE", "ANOMALY_RUB"])
def test_stream_produces_structured_predictions(monitor, cond):
    """Structure/consistency of every prediction (input: simulated signal at the model's rate)."""
    monitor.reset()
    fs = monitor.dsp.sample_rate_hz
    sim = VibrationSimulator(sample_rate_hz=fs, seed=123, condition=cond)
    preds = []
    for _ in range(12):
        preds += monitor.push_samples(sim.generate(int(fs / 2)), source="simulation")
    n, w, h = int(fs * 6), monitor.dsp.window_length, monitor.dsp.hop_length
    assert len(preds) == (n - w) // h + 1
    states = set(monitor.class_names) | {monitor.unknown_name}
    for p in preds:
        assert FIELDS <= set(p)
        assert abs(sum(p["probabilities"]) - 1.0) < 0.02
        assert p["predicted_class"] == monitor.class_names[int(np.argmax(p["probabilities"]))]
        assert p["is_anomaly"] == (p["anomaly_score"] > p["anomaly_threshold"])
        assert p["raw_state"] == (monitor.unknown_name if p["is_anomaly"] else p["predicted_class"])
        assert p["final_state"] in states
        assert 0.0 <= p["severity"] <= 1.0 and 0 <= p["health"] <= 100 and p["tier"] in TIERS
        assert p["inference_location"] == "laptop"


def test_real_recordings_recognised(monitor, heldout):
    """Held-out real recordings: right fault type at the end of 5 s, tier follows the fault size."""
    for label in ("NORMAL", "IMBALANCE"):
        hits = 0
        recs = heldout[label][:6]
        for s in recs:
            monitor.reset()
            last = monitor.push_samples(s.data)[-1]
            hits += last["final_state"] == label
        assert hits >= len(recs) - 1, label
    big = [s for s in heldout["IMBALANCE"] if s.meta["severity_label"] == "35g"][:3]
    for s in big:
        monitor.reset()
        assert monitor.push_samples(s.data)[-1]["tier"] in ("WARNING", "CRITICAL")


def test_still_sensor_is_no_vibration(monitor):
    monitor.reset()
    fs = int(monitor.dsp.sample_rate_hz)
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.normal(0, 0.01, 3 * fs), rng.normal(0, 0.01, 3 * fs), 1 + rng.normal(0, 0.01, 3 * fs)])
    p = monitor.push_samples(x)[-1]
    assert p["still"] and p["condition"] == "NO VIBRATION" and p["tier"] == "HEALTHY"


def test_backends_agree(monitor, heldout):
    ref = MotorMonitor(backend="int8_reference")
    for s in heldout["IMBALANCE"][:2] + heldout["NORMAL"][:1]:
        monitor.reset()
        ref.reset()
        a = monitor.push_samples(s.data)
        b = ref.push_samples(s.data)
        assert [p["predicted_class"] for p in a] == [p["predicted_class"] for p in b]
        assert np.max(np.abs(np.array([p["severity"] for p in a]) - [p["severity"] for p in b])) < 0.03


def test_windower_hop_accounting():
    w = StreamingWindower(1024, 512)
    got = []
    for n in (300, 300, 500, 1, 1000, 2048):
        got += w.push(np.zeros((n, 3)))
    assert len(got) == (4149 - 1024) // 512 + 1
    w.reset()
    seq = np.arange(3000 * 3, dtype=float).reshape(3000, 3)
    wins = w.push(seq[:1500]) + w.push(seq[1500:])
    assert np.array_equal(wins[1][0], seq[512])


def test_smoother_rules():
    s = DecisionSmoother(3, 2)
    assert [s.update(v) for v in ["A", "B", "B", "A", "C", "A"]] == ["A", "A", "B", "B", "B", "A"]
