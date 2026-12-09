// Feature extractor - float32 C++ port of src/dsp/features.py.
// Feature order, scaling and every constant come from the generated header
// include/model/model_params.h (written by scripts/export_firmware.py).
#pragma once
#include <stdint.h>

#include "fft.h"
#include "model_params.h"

namespace motor {

class FeatureExtractor {
 public:
  static const int N = model::kWindowLength;
  static const int K = model::kNumBins;  // N/2 + 1
  static const int F = model::kNumFeatures;

  bool begin();

  // Computes the feature vector of one window.
  // ax/ay/az: N samples each in g. They are MODIFIED IN PLACE (mean removed)
  // to avoid an extra 12 KB of RAM.
  void compute(float* ax, float* ay, float* az, float* out);

  // Convenience: int16 counts (interleaved x,y,z) -> g -> compute.
  void compute_from_counts(const int16_t* xyz, float* out);

  // Combined one-sided power spectrum of the last window (A_x^2+A_y^2+A_z^2).
  const float* power() const { return power_; }
  int dominant_bin() const { return k_dom_; }
  float rot_hz() const { return rot_hz_; }  // shaft-speed estimate of the last window (0 if disabled)

 private:
  Fft fft_;
  float window_[N];
  float re_[N];
  float im_[N];
  float power_[K];
  float buf_[3][N];  // used only by compute_from_counts
  float window_sum_ = 0.f;
  int k_dom_ = 0;
  float rot_hz_ = 0.f;
  float range_energy(int center) const;
  float rot_energy(int center) const;
};

}  // namespace motor
