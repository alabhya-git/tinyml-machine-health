#include "features.h"

#include <math.h>

namespace motor {

namespace {
inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
}  // namespace

bool FeatureExtractor::begin() {
  if (!fft_.begin(N)) return false;
  const double two_pi = 6.283185307179586476925286766559;
  double sum = 0.0;
  for (int i = 0; i < N; ++i) {
    window_[i] = static_cast<float>(0.5 - 0.5 * cos(two_pi * i / N));  // periodic Hann
    sum += window_[i];
  }
  window_sum_ = static_cast<float>(sum);
  return true;
}

float FeatureExtractor::range_energy(int center) const {
  const int kmax = K - 1;
  const int lo = clampi(center - model::kHarmonicTolBins, model::kMinBin, kmax);
  const int hi = clampi(center + model::kHarmonicTolBins, model::kMinBin, kmax);
  float e = 0.f;
  for (int k = lo; k <= hi; ++k) e += power_[k];
  return e;
}

void FeatureExtractor::compute_from_counts(const int16_t* xyz, float* out) {
  for (int i = 0; i < N; ++i) {
    buf_[0][i] = static_cast<float>(xyz[3 * i + 0]) * model::kLsbG;
    buf_[1][i] = static_cast<float>(xyz[3 * i + 1]) * model::kLsbG;
    buf_[2][i] = static_cast<float>(xyz[3 * i + 2]) * model::kLsbG;
  }
  compute(buf_[0], buf_[1], buf_[2], out);
}

void FeatureExtractor::compute(float* ax, float* ay, float* az, float* out) {
  float* axes[3] = {ax, ay, az};
  const float eps = model::kLogEps;
  const float floor_g = model::kRmsFloorG;
  float m2_axis[3];
  int o = 0;

  // ---- 1-3: time domain, per axis ----------------------------------------
  for (int a = 0; a < 3; ++a) {
    float* x = axes[a];
    float s = 0.f;
    for (int i = 0; i < N; ++i) s += x[i];
    const float mean = s / N;
    float s2 = 0.f, s4 = 0.f, mx = -1e30f, mn = 1e30f, peak = 0.f;
    for (int i = 0; i < N; ++i) {
      const float d = x[i] - mean;
      x[i] = d;
      const float d2 = d * d;
      s2 += d2;
      s4 += d2 * d2;
      if (d > mx) mx = d;
      if (d < mn) mn = d;
      const float ad = fabsf(d);
      if (ad > peak) peak = ad;
    }
    const float m2 = s2 / N;
    const float m4 = s4 / N;
    const float rms = sqrtf(m2);
    m2_axis[a] = m2;
    const bool valid = rms > floor_g;
    out[o++] = log10f(rms + eps);
    out[o++] = log10f((mx - mn) + eps);
    out[o++] = valid ? log10f(peak / rms) : 0.f;
    out[o++] = valid ? log10f(m4 / (m2 * m2)) : 0.f;
  }
  const float rms_total = sqrtf(m2_axis[0] + m2_axis[1] + m2_axis[2]);

  // ---- 4: combined one-sided power spectrum --------------------------------
  const float scale = 2.f / window_sum_;
  const float scale2 = scale * scale;
  for (int k = 0; k < K; ++k) power_[k] = 0.f;
  for (int a = 0; a < 3; ++a) {
    const float* d = axes[a];
    for (int i = 0; i < N; ++i) {
      re_[i] = d[i] * window_[i];
      im_[i] = 0.f;
    }
    fft_.forward(re_, im_);
    for (int k = 0; k < K; ++k) {
      float p = (re_[k] * re_[k] + im_[k] * im_[k]) * scale2;
      if (k == 0 || k == K - 1) p *= 0.25f;  // DC and Nyquist are not doubled
      power_[k] += p;
    }
  }

  // ---- 5: spectral features over [kMinBin, N/2] ------------------------------
  const int kmin = model::kMinBin;
  const int kmax = K - 1;
  float total = 0.f, wsum = 0.f, pmax = -1.f;
  int kd = kmin;
  for (int k = kmin; k <= kmax; ++k) {
    const float p = power_[k];
    total += p;
    wsum += p * (k * model::kBinHz);
    if (p > pmax) {  // strict '>' -> first maximum, like numpy.argmax
      pmax = p;
      kd = k;
    }
  }
  k_dom_ = kd;
  const bool has_energy = total > model::kTotalEnergyFloor;
  float entropy = 0.f;
  if (has_energy) {
    float acc = 0.f;
    for (int k = kmin; k <= kmax; ++k) {
      const float pr = power_[k] / total;
      if (pr > 0.f) acc += pr * logf(pr);
    }
    entropy = -acc / logf(static_cast<float>(kmax - kmin + 1));
  }
  const float e1 = range_energy(kd);
  float ratios[3] = {0.f, 0.f, 0.f};
  const int centers[3] = {2 * kd, 3 * kd, kd / 2};
  const bool ok[3] = {2 * kd <= kmax, 3 * kd <= kmax, (kd / 2) >= kmin};
  for (int r = 0; r < 3; ++r) {
    if (!ok[r] || !has_energy) continue;
    const float e = range_energy(centers[r]);
    const float den = e1 + e;
    if (den > model::kTotalEnergyFloor) ratios[r] = e / den;
  }

  // ---- 6: temporal irregularity ------------------------------------------------
  const int seg_len = N / model::kNumSegments;
  float seg_rms[model::kNumSegments];
  float seg_mean = 0.f;
  for (int s = 0; s < model::kNumSegments; ++s) {
    float acc = 0.f;
    for (int i = s * seg_len; i < (s + 1) * seg_len; ++i)
      acc += ax[i] * ax[i] + ay[i] * ay[i] + az[i] * az[i];
    seg_rms[s] = sqrtf(acc / seg_len);
    seg_mean += seg_rms[s];
  }
  seg_mean /= model::kNumSegments;
  float seg_var = 0.f;
  for (int s = 0; s < model::kNumSegments; ++s) {
    const float dv = seg_rms[s] - seg_mean;
    seg_var += dv * dv;
  }
  seg_var /= model::kNumSegments;
  const float seg_cv = seg_mean > floor_g ? sqrtf(seg_var) / seg_mean : 0.f;

  out[o++] = log10f(rms_total + eps);
  out[o++] = has_energy ? kd * model::kBinHz : 0.f;
  out[o++] = log10f(sqrtf(power_[kd]) + eps);
  out[o++] = has_energy ? wsum / total : 0.f;
  out[o++] = entropy;
  out[o++] = ratios[0];
  out[o++] = ratios[1];
  out[o++] = ratios[2];
  out[o++] = log10f(seg_cv + model::kCvOffset);

  // ---- 7: band-energy fractions ---------------------------------------------------
  for (int b = 0; b < model::kNumBands; ++b) {
    float e = 0.f;
    for (int k = model::kBandStart[b]; k < model::kBandEnd[b]; ++k) e += power_[k];
    out[o++] = has_energy ? e / total : 0.f;
  }

  // ---- 8: shaft speed (1x) from harmonic-sum peak ------------------------------------
#if MODEL_HAS_ROT_FEATURE
  {
    float s_prev = 0.f, s_best = -1.f, s_before = 0.f, s_after = 0.f;
    int kb = model::kRotMinBin;
    bool want_after = false;
    for (int k = model::kRotMinBin; k <= model::kRotMaxBin; ++k) {
      const float s = rot_energy(k) + rot_energy(2 * k) + rot_energy(3 * k);
      if (want_after) {
        s_after = s;
        want_after = false;
      }
      if (s > s_best) {  // first maximum, like numpy.argmax
        s_best = s;
        kb = k;
        s_before = s_prev;
        want_after = true;
      }
      s_prev = s;
    }
    float off = 0.f;
    if (kb > model::kRotMinBin && kb < model::kRotMaxBin) {
      const float den = s_before - 2.f * s_best + s_after;
      if (den < 0.f) {
        off = 0.5f * (s_before - s_after) / den;
        off = off < -0.5f ? -0.5f : (off > 0.5f ? 0.5f : off);
      }
    }
    rot_hz_ = has_energy ? (kb + off) * model::kBinHz : 0.f;
    out[o++] = rot_hz_;
  }
#endif
}

float FeatureExtractor::rot_energy(int center) const {
  const int kmax = K - 1;
  const int lo = clampi(center - model::kRotTolBins, model::kMinBin, kmax);
  const int hi = clampi(center + model::kRotTolBins, model::kMinBin, kmax);
  float e = 0.f;
  for (int k = lo; k <= hi; ++k) e += power_[k];
  return e;
}

}  // namespace motor
