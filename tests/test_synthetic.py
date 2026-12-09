import numpy as np
import pytest

from src.data.synthetic import ALL_CONDITIONS, KNOWN_CONDITIONS, VibrationSimulator, generate_session
from src.dsp.features import extract_features


def test_reproducible_same_seed():
    a, _, _ = generate_session("NORMAL", 3.0, 800, seed=np.random.SeedSequence([1, 2, 3]))
    b, _, _ = generate_session("NORMAL", 3.0, 800, seed=np.random.SeedSequence([1, 2, 3]))
    assert np.array_equal(a, b)


def test_independent_sessions_differ():
    a, ma, _ = generate_session("NORMAL", 3.0, 800, seed=np.random.SeedSequence([1, 0, 0]))
    b, mb, _ = generate_session("NORMAL", 3.0, 800, seed=np.random.SeedSequence([1, 0, 1]))
    assert not np.array_equal(a, b)
    assert ma.f_rot_hz != mb.f_rot_hz  # new machine draw per session


@pytest.mark.parametrize("cond", ALL_CONDITIONS)
def test_shape_units_quantisation(cond):
    x, _, _ = generate_session(cond, 2.0, 800, seed=5)
    assert x.shape == (1600, 3)
    counts = x / 0.0039
    assert np.allclose(counts, np.rint(counts), atol=1e-6), "values must sit on the 3.9 mg LSB grid"
    assert np.all(np.abs(x) <= 4.0 + 1e-9), "clipped to +/-4 g range"
    g = np.linalg.norm(x.mean(axis=0))
    assert 0.9 < g < 1.1, "gravity vector present (~1 g)"


def test_off_is_quiet_and_running_vibrates():
    off, _, _ = generate_session("OFF", 3.0, 800, seed=11)
    run, _, _ = generate_session("NORMAL", 3.0, 800, seed=11)
    assert off.std(axis=0).max() < run.std(axis=0).max()


def test_condition_switch_changes_signal_not_labels():
    sim = VibrationSimulator(seed=3, condition="NORMAL")
    sim.generate(1600)
    rms_normal = sim.generate(1600).std(axis=0).sum()
    sim.set_condition("IMBALANCE", severity=2.0)
    sim.generate(1600)  # transition
    rms_imb = sim.generate(1600).std(axis=0).sum()
    assert rms_imb > rms_normal
    assert sim.condition == "IMBALANCE"


def test_streaming_is_phase_continuous():
    """Chunked generation must not produce discontinuities at chunk boundaries."""
    sim = VibrationSimulator(seed=9, condition="IMBALANCE")
    sim.machine.sensor_noise_g[:] = 0.0
    sim.machine.mech_noise_g = 0.0
    sim.machine.resonance_noise_g = 0.0
    x = np.concatenate([sim.generate(n) for n in (100, 37, 250, 513)])
    d = np.abs(np.diff(x[:, 0]))
    # steps across chunk boundaries look like ordinary in-chunk steps
    boundaries = np.cumsum([100, 37, 250]) - 1
    assert d[boundaries].max() <= 1.5 * np.percentile(d, 99)


def test_classes_not_trivially_separable_by_rms():
    """Overlap check: NORMAL and IMBALANCE RMS distributions overlap across sessions."""
    rms = {"NORMAL": [], "IMBALANCE": []}
    for c in rms:
        for s in range(25):
            x, _, _ = generate_session(c, 1.5, 800, seed=np.random.SeedSequence([42, KNOWN_CONDITIONS.index(c), s]))
            rms[c].append(np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean()))
    assert max(rms["NORMAL"]) > min(rms["IMBALANCE"])


def test_features_finite_for_all_conditions(dsp):
    for cond in ALL_CONDITIONS:
        x, _, _ = generate_session(cond, 2.0, dsp.sample_rate_hz, seed=1)
        f = extract_features(x[:dsp.window_length], dsp)
        assert np.all(np.isfinite(f))
