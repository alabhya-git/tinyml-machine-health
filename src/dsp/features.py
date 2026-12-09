"""Reference vibration feature extractor.

THIS FILE DEFINES THE FEATURE CONTRACT. ``firmware/lib/motor_dsp/src/features.cpp``
implements exactly the same steps in float32; ``tests/test_firmware_parity.py``
compiles that C++ on the host and checks it against this implementation using
the golden windows exported by ``scripts/export_firmware.py``.

Input : window of shape (N, 3) [or batch (B, N, 3)] of acceleration in g.
Output: feature vector of length F (see ``feature_names``).

Steps (per window)
  1. Per-axis mean removal (removes gravity / DC):  d = x - mean(x)
  2. Time-domain per axis: log10(rms+eps), log10(p2p+eps),
     log10(crest), crest = max|d|/rms  and  log10(kurtosis), kurtosis =
     mean(d^4)/mean(d^2)^2  (both >= 1 by construction; feature = 0 if
     rms <= rms_floor). Heavy-tailed statistics are log-compressed so that
     impact-rich windows do not dominate standardised distances.
  3. log10(total rms + eps), total rms = sqrt(sum_axis mean(d^2))
  4. Periodic Hann window, rFFT, one-sided amplitude spectrum in g:
        A[k] = 2|X[k]| / sum(w)   (k = 1..N/2-1),  A[0], A[N/2] = |X| / sum(w)
     Combined power over axes: P[k] = Ax^2 + Ay^2 + Az^2
  5. Spectral features over bins k in [min_bin, N/2]:
        dominant bin (first maximum), dominant frequency (Hz),
        log10(dominant amplitude = sqrt(P[k_dom]) + eps),
        centroid (Hz), normalised spectral entropy,
        harmonic ratios  E(2k)/(E(k)+E(2k)), E(3k)/(E(k)+E(3k)),
        sub-harmonic ratio E(k//2)/(E(k)+E(k//2))
        where E(c) = sum P[max(min_bin,c-tol) .. min(N/2,c+tol)]
  6. Temporal irregularity: log10(cv + 0.01) where cv is the coefficient of
     variation of the RMS of the 3-axis dynamic magnitude over
     ``num_segments`` equal sub-windows (cv = 0 if mean RMS <= rms_floor).
  7. Band-energy fractions sum(P[band]) / sum(P[min_bin:]) for configured bands.
  8. Shaft-speed (1x) estimate rot_freq_hz: k* = first argmax over
     k in [rot_min_bin, rot_max_bin] of S(k) = E'(k) + E'(2k) + E'(3k), with
     E'(c) = sum P[max(min_bin,c-rot_tol) .. min(N/2,c+rot_tol)]; refined by a
     parabola through S(k*-1), S(k*), S(k*+1) (offset clamped to +-0.5 bin,
     only when k* is strictly inside the search range and the parabola opens
     downward); rot_freq_hz = (k* + offset) * bin_hz, 0 if no energy.
"""
from __future__ import annotations

import numpy as np

from src.config import DspParams

AXES = ("x", "y", "z")
PER_AXIS = ("log_rms", "log_p2p", "log_crest", "log_kurtosis")
CV_OFFSET = 0.01
GLOBAL = (
    "log_rms_total",
    "dom_freq_hz",
    "log_dom_amp",
    "spectral_centroid_hz",
    "spectral_entropy",
    "harmonic2_ratio",
    "harmonic3_ratio",
    "subharmonic_ratio",
    "log_segment_rms_cv",
)


def feature_names(p: DspParams) -> list[str]:
    names = [f"{f}_{a}" for a in AXES for f in PER_AXIS]
    names += list(GLOBAL)
    for lo, hi in p.band_edges_hz:
        names.append(f"band_{lo:g}_{hi:g}hz_frac")
    if p.rot_max_bin > 0:
        names.append("rot_freq_hz")
    return names


def hann_periodic(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


def amplitude_spectrum(detrended: np.ndarray, window: np.ndarray) -> np.ndarray:
    """One-sided amplitude spectrum in g along the last axis (length N even)."""
    spec = np.abs(np.fft.rfft(detrended * window, axis=-1)) * (2.0 / window.sum())
    spec[..., 0] *= 0.5
    spec[..., -1] *= 0.5
    return spec


def _range_energy(cum: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Sum of P[lo..hi] inclusive using a zero-prefixed cumulative sum (B, K+1)."""
    rows = np.arange(cum.shape[0])
    return cum[rows, hi + 1] - cum[rows, lo]


def extract_features(windows: np.ndarray, p: DspParams) -> np.ndarray:
    """Feature vector(s) for window(s) of shape (N, 3) or (B, N, 3)."""
    w = np.asarray(windows, dtype=np.float64)
    single = w.ndim == 2
    if single:
        w = w[None]
    if w.shape[1:] != (p.window_length, 3):
        raise ValueError(f"expected (*, {p.window_length}, 3) window, got {w.shape}")
    b, n, _ = w.shape
    eps, floor = p.log_eps, p.rms_floor_g

    # ---- 1-3: time domain ------------------------------------------------
    d = w - w.mean(axis=1, keepdims=True)  # (B, N, 3)
    m2 = np.mean(d * d, axis=1)  # (B, 3)
    rms = np.sqrt(m2)
    p2p = d.max(axis=1) - d.min(axis=1)
    peak = np.abs(d).max(axis=1)
    m4 = np.mean(d**4, axis=1)
    valid = rms > floor
    safe_rms = np.where(valid, rms, 1.0)
    crest = np.where(valid, np.log10(np.where(valid, peak / safe_rms, 1.0)), 0.0)
    kurt = np.where(valid, np.log10(np.where(valid, m4 / (safe_rms**4), 1.0)), 0.0)
    rms_total = np.sqrt(m2.sum(axis=1))

    per_axis = np.stack(
        [np.log10(rms + eps), np.log10(p2p + eps), crest, kurt], axis=-1
    )  # (B, 3, 4)
    per_axis = per_axis.reshape(b, 12)

    # ---- 4: spectrum -------------------------------------------------------
    win = hann_periodic(n)
    amp = amplitude_spectrum(np.transpose(d, (0, 2, 1)), win)  # (B, 3, K)
    power = np.sum(amp * amp, axis=1)  # (B, K)
    k_count = power.shape[1]
    kmin = p.min_bin
    pr = power[:, kmin:]
    total = pr.sum(axis=1)
    has_energy = total > p.total_energy_floor
    safe_total = np.where(has_energy, total, 1.0)

    k_dom = kmin + np.argmax(pr, axis=1)  # first maximum, like the C++ loop
    rows = np.arange(b)
    dom_freq = np.where(has_energy, k_dom * p.bin_hz, 0.0)
    dom_amp = np.sqrt(power[rows, k_dom])
    freqs = np.arange(k_count) * p.bin_hz
    centroid = np.where(has_energy, (pr * freqs[kmin:]).sum(axis=1) / safe_total, 0.0)

    prob = pr / safe_total[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(prob > 0, prob * np.log(np.where(prob > 0, prob, 1.0)), 0.0)
    entropy = np.where(has_energy, -plogp.sum(axis=1) / np.log(pr.shape[1]), 0.0)

    # ---- harmonic ratios ---------------------------------------------------
    cum = np.concatenate([np.zeros((b, 1)), np.cumsum(power, axis=1)], axis=1)
    tol = p.harmonic_tol_bins
    kmax = k_count - 1

    def energy_at(center: np.ndarray) -> np.ndarray:
        lo = np.clip(center - tol, kmin, kmax)
        hi = np.clip(center + tol, kmin, kmax)
        return _range_energy(cum, lo, hi)

    e1 = energy_at(k_dom)

    def ratio(center: np.ndarray, ok: np.ndarray) -> np.ndarray:
        c = np.where(ok, center, kmin)
        e = energy_at(c)
        den = e1 + e
        good = ok & has_energy & (den > p.total_energy_floor)
        return np.where(good, e / np.where(good, den, 1.0), 0.0)

    h2 = ratio(2 * k_dom, 2 * k_dom <= kmax)
    h3 = ratio(3 * k_dom, 3 * k_dom <= kmax)
    sub = ratio(k_dom // 2, (k_dom // 2) >= kmin)

    # ---- 6: temporal irregularity -----------------------------------------
    mag2 = np.sum(d * d, axis=2)  # (B, N)
    seg = np.sqrt(mag2.reshape(b, p.num_segments, n // p.num_segments).mean(axis=2))
    seg_mean = seg.mean(axis=1)
    seg_std = np.sqrt(np.mean((seg - seg_mean[:, None]) ** 2, axis=1))
    seg_ok = seg_mean > floor
    seg_cv = np.where(seg_ok, seg_std / np.where(seg_ok, seg_mean, 1.0), 0.0)

    # ---- 7: band fractions -------------------------------------------------
    bands = []
    for start, end in p.band_bins:
        e = cum[:, end] - cum[:, start]
        bands.append(np.where(has_energy, e / safe_total, 0.0))

    glob = np.stack(
        [
            np.log10(rms_total + eps),
            dom_freq,
            np.log10(dom_amp + eps),
            centroid,
            entropy,
            h2,
            h3,
            sub,
            np.log10(seg_cv + CV_OFFSET),
        ],
        axis=1,
    )
    parts = [per_axis, glob, np.stack(bands, axis=1)]

    # ---- 8: shaft speed ----------------------------------------------------
    if p.rot_max_bin > 0:
        rt = p.rot_tol_bins

        def e_rot(c: np.ndarray) -> np.ndarray:
            lo = np.clip(c - rt, kmin, kmax)
            hi = np.clip(c + rt, kmin, kmax)
            return _range_energy(cum, lo, hi)

        ks = np.arange(p.rot_min_bin, p.rot_max_bin + 1)
        S = np.stack([e_rot(np.full(b, k)) + e_rot(np.full(b, 2 * k)) + e_rot(np.full(b, 3 * k)) for k in ks], axis=1)
        j = np.argmax(S, axis=1)
        inner = (j > 0) & (j < len(ks) - 1)
        jm, jp = np.clip(j - 1, 0, len(ks) - 1), np.clip(j + 1, 0, len(ks) - 1)
        a, c0, c = S[rows, jm], S[rows, j], S[rows, jp]
        den = a - 2.0 * c0 + c
        use = inner & (den < 0)
        off = np.where(use, 0.5 * (a - c) / np.where(use, den, 1.0), 0.0)
        off = np.clip(off, -0.5, 0.5)
        rot = np.where(has_energy, (ks[j] + off) * p.bin_hz, 0.0)
        parts.append(rot[:, None])
    feats = np.concatenate(parts, axis=1)
    return feats[0] if single else feats


def combined_spectrum(window: np.ndarray, p: DspParams) -> tuple[np.ndarray, np.ndarray]:
    """(freqs_hz, combined amplitude sqrt(sum_axis A^2)) for display purposes."""
    w = np.asarray(window, dtype=np.float64)
    d = w - w.mean(axis=0, keepdims=True)
    amp = amplitude_spectrum(d.T, hann_periodic(w.shape[0]))
    freqs = np.arange(amp.shape[1]) * (p.sample_rate_hz / w.shape[0])
    return freqs, np.sqrt(np.sum(amp * amp, axis=0))


def counts_to_g(counts: np.ndarray, p: DspParams) -> np.ndarray:
    """Exactly what the firmware does: float(count) * lsb_g."""
    return np.asarray(counts, dtype=np.float64) * p.lsb_g


def g_to_counts(acc_g: np.ndarray, p: DspParams) -> np.ndarray:
    c = np.rint(np.asarray(acc_g, dtype=np.float64) / p.lsb_g)
    return np.clip(c, -p.max_counts - 1, p.max_counts).astype(np.int16)
