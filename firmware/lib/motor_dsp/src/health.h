// Health / tier decision layer and on-device baseline learning. Portable C++11.
// Health arithmetic mirrors src/inference/health.py (THE contract).
#pragma once
#include <stdint.h>

#include "model_params.h"

namespace motor {

enum Tier : uint8_t { TIER_HEALTHY = 0, TIER_WATCH = 1, TIER_WARNING = 2, TIER_CRITICAL = 3 };
const char* tier_name(int tier);

int tier_of_level(float level);

// Condition level in [0,1] for one window (see health.py step 1).
float instantaneous_level(int pred, float severity, float score, float threshold, bool* unknown);

class HealthTracker {
 public:
  void reset() { have_ = false; tier_ = 0; level_s_ = 0.f; }
  // returns smoothed level; health() / tier() valid afterwards
  float update(float level);
  int health() const;
  int tier() const { return tier_; }
  float level_smoothed() const { return level_s_; }

 private:
  bool have_ = false;
  int tier_ = 0;
  float level_s_ = 0.f;
};

// ---------------------------------------------------------------------------
// Personal baseline ("LEARN"): learns THIS machine's normal on the device.
// Phase A: Welford mean/variance of the standardised features over kLearnWindowsA
// windows. Phase B: deviation d = sqrt(mean_i ((z_i - mu_i)/sd_i)^2) of
// kLearnWindowsB further windows -> threshold = max(kLearnMinThr, kLearnMargin * max d).
// Afterwards deviation(z) / threshold is a calibrated "unlike my normal" ratio.
class PersonalBaseline {
 public:
  static const int F = model::kNumFeatures;
  static const int kLearnWindowsA = 40;
  static const int kLearnWindowsB = 20;
  enum State : uint8_t { EMPTY = 0, LEARNING_A = 1, LEARNING_B = 2, READY = 3 };

  void clear();
  void start();
  // feed one standardised feature vector while learning; returns true when finished
  bool feed(const float* z);
  float deviation(const float* z, int* top_feature = nullptr, float* top_sigma = nullptr) const;
  State state() const { return state_; }
  bool ready() const { return state_ == READY; }
  int progress_percent() const;
  float threshold() const { return thr_; }

  // persistence (flat blob, versioned by feature count + model version hash)
  struct Blob {
    uint32_t magic;
    uint32_t model_hash;
    int32_t num_features;
    float mean[F];
    float sd[F];
    float thr;
  };
  void to_blob(Blob* b) const;
  bool from_blob(const Blob& b);
  static uint32_t model_hash();

 private:
  State state_ = EMPTY;
  int n_ = 0;
  double m_[F];
  double s_[F];
  float mean_[F];
  float sd_[F];
  float max_dev_ = 0.f;
  float thr_ = 0.f;
};

}  // namespace motor
