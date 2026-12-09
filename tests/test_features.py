import pytest
import numpy as np

from src.config import DspParams
from src.dsp.features import amplitude_spectrum, extract_features, feature_names, hann_periodic


def tone(fs, n, f, amp, axis=0, extra=None):
    t = np.arange(n) / fs
    w = np.zeros((n, 3))
    w[:, 2] = 1.0  # gravity on z
    w[:, axis] += amp * np.sin(2 * np.pi * f * t)
    if extra:
        for f2, a2 in extra:
            w[:, axis] += a2 * np.sin(2 * np.pi * f2 * t + 0.3)
    return w


def idx(dsp, name):
    return list(dsp.feature_names).index(name)


def test_feature_contract(dsp):
    names = feature_names(dsp)
    assert len(names) == dsp.num_features == 12 + 9 + len(dsp.band_bins) + (1 if dsp.rot_max_bin else 0)
    assert names[:4] == ["log_rms_x", "log_p2p_x", "log_crest_x", "log_kurtosis_x"]
    assert names[-1] == "rot_freq_hz" and names[-2].startswith("band_800_1600")
    assert len(set(names)) == len(names)


def test_fft_amplitude_and_frequency(dsp):
    """Bin-centred sinusoid: one-sided Hann-corrected amplitude == true amplitude."""
    n, fs = dsp.window_length, dsp.sample_rate_hz
    k = 40
    f = k * fs / n  # 31.25 Hz exactly on a bin
    x = 0.25 * np.sin(2 * np.pi * f * np.arange(n) / fs)
    a = amplitude_spectrum(x - x.mean(), hann_periodic(n))
    assert np.argmax(a) == k
    assert abs(a[k] - 0.25) < 1e-9
    feats = extract_features(tone(fs, n, f, 0.25), dsp)
    assert abs(feats[idx(dsp, "dom_freq_hz")] - f) < 1e-9
    assert abs(10 ** feats[idx(dsp, "log_dom_amp")] - 0.25) < 1e-4


def test_gravity_invariance(dsp):
    w = tone(dsp.sample_rate_hz, dsp.window_length, 37.0, 0.05)
    shifted = w + np.array([0.3, -0.2, 0.1])
    assert np.allclose(extract_features(w, dsp), extract_features(shifted, dsp), atol=1e-9)


def test_amplitude_scaling(dsp):
    w = tone(dsp.sample_rate_hz, dsp.window_length, 37.0, 0.05)
    w2 = w.copy()
    w2[:, 0] *= 2
    f1, f2 = extract_features(w, dsp), extract_features(w2, dsp)
    assert abs((f2[idx(dsp, "log_rms_x")] - f1[idx(dsp, "log_rms_x")]) - np.log10(2)) < 1e-4
    # dimensionless features unchanged by scale
    for name in ("log_crest_x", "log_kurtosis_x", "spectral_entropy", "dom_freq_hz"):
        assert abs(f2[idx(dsp, name)] - f1[idx(dsp, name)]) < 1e-6


def test_sine_statistics(dsp):
    """Pure sine: crest = sqrt(2), kurtosis = 1.5 (approximately, finite window)."""
    w = tone(dsp.sample_rate_hz, dsp.window_length, 50.0, 0.1)
    f = extract_features(w, dsp)
    assert abs(10 ** f[idx(dsp, "log_crest_x")] - np.sqrt(2)) < 0.01
    assert abs(10 ** f[idx(dsp, "log_kurtosis_x")] - 1.5) < 0.02


def test_harmonic_ratio(dsp):
    fs, n = dsp.sample_rate_hz, dsp.window_length
    f0 = 40 * fs / n
    pure = extract_features(tone(fs, n, f0, 0.1), dsp)
    harm = extract_features(tone(fs, n, f0, 0.1, extra=[(2 * f0, 0.05)]), dsp)
    i = idx(dsp, "harmonic2_ratio")
    assert pure[i] < 0.01
    assert abs(harm[i] - 0.05**2 / (0.1**2 + 0.05**2)) < 0.02


def test_band_fractions_sum_to_one(dsp):
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.02, (dsp.window_length, 3))
    f = extract_features(w, dsp)
    nb = len(dsp.band_bins)
    bands = f[-nb - 1:-1] if dsp.rot_max_bin else f[-nb:]
    assert abs(bands.sum() - 1.0) < 1e-9  # bands tile [min_bin, Nyquist] exactly
    assert np.all(bands >= 0)


def test_zero_signal_safe(dsp):
    """Perfectly still sensor (OFF edge case): no NaN/inf, defined fallbacks."""
    w = np.zeros((dsp.window_length, 3))
    w[:, 2] = 1.0
    f = extract_features(w, dsp)
    assert np.all(np.isfinite(f))
    assert f[idx(dsp, "dom_freq_hz")] == 0 and f[idx(dsp, "log_crest_x")] == 0


def test_batch_equals_single(dsp):
    rng = np.random.default_rng(1)
    b = rng.normal(0, 0.03, (5, dsp.window_length, 3))
    fb = extract_features(b, dsp)
    for i in range(5):
        assert np.allclose(fb[i], extract_features(b[i], dsp))


def test_bins_exported_consistently(dsp):
    d = DspParams.from_dict(dsp.to_dict())
    assert d == dsp
    assert dsp.band_bins[0][0] == dsp.min_bin
    assert dsp.band_bins[-1][1] == dsp.n_bins
    for (s0, e0), (s1, e1) in zip(dsp.band_bins, dsp.band_bins[1:]):
        assert e0 == s1, "bands must be contiguous"


@pytest.mark.parametrize("f0", [12.3, 25.0, 47.5, 61.0])
def test_shaft_speed_estimate(dsp, f0):
    """1x + harmonics + noise -> rot_freq_hz within half a bin of the true shaft speed."""
    fs, n = dsp.sample_rate_hz, dsp.window_length
    t = np.arange(n) / fs
    rng = np.random.default_rng(1)
    sig = 0.3 * np.sin(2 * np.pi * f0 * t) + 0.15 * np.sin(2 * np.pi * 2 * f0 * t + 1) + 0.1 * np.sin(2 * np.pi * 3 * f0 * t)
    w = np.column_stack([sig + rng.normal(0, 0.02, n), 0.5 * sig + rng.normal(0, 0.02, n), 1 + rng.normal(0, 0.02, n)])
    rot = extract_features(w, dsp)[dsp.feature_names.index("rot_freq_hz")]
    assert abs(rot - f0) <= 0.5 * dsp.bin_hz + 0.05
