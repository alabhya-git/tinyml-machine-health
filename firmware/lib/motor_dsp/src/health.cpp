#include "health.h"

#include <math.h>
#include <string.h>

namespace motor {

static const float kEdges[3] = {model::kTierWatch, model::kTierWarning, model::kTierCritical};
static const char* const kTierNames[4] = {"HEALTHY", "WATCH", "WARNING", "CRITICAL"};

const char* tier_name(int tier) { return (tier >= 0 && tier < 4) ? kTierNames[tier] : "?"; }

int tier_of_level(float level) {
  int t = 0;
  for (int i = 0; i < 3; ++i)
    if (level >= kEdges[i]) t = i + 1;
  return t;
}

float instantaneous_level(int pred, float severity, float score, float threshold, bool* unknown) {
  float sev = severity < 0.f ? 0.f : (severity > 1.f ? 1.f : severity);
  const float known = (pred == model::kNormalClassIndex) ? 0.f : sev;
  const bool unk = score > threshold;
  if (unknown) *unknown = unk;
  if (!unk) return known;
  const float ratio = threshold > 0.f ? score / threshold : model::kUnknownFullRatio;
  float lu = (ratio - 1.f) / (model::kUnknownFullRatio - 1.f);
  lu = lu < 0.f ? 0.f : (lu > 1.f ? 1.f : lu);
  if (lu < model::kUnknownMinLevel) lu = model::kUnknownMinLevel;
  return known > lu ? known : lu;
}

float HealthTracker::update(float level) {
  if (!have_) {
    level_s_ = level;
    have_ = true;
  } else {
    level_s_ = level_s_ + model::kHealthAlpha * (level - level_s_);
  }
  const int up = tier_of_level(level_s_);
  if (up > tier_) {
    tier_ = up;
  } else {
    while (tier_ > 0 && level_s_ < kEdges[tier_ - 1] - model::kTierHysteresis) --tier_;
  }
  return level_s_;
}

int HealthTracker::health() const { return static_cast<int>(lrintf(100.f * (1.f - level_s_))); }

// ------------------------------------------------------------ personal baseline
void PersonalBaseline::clear() {
  state_ = EMPTY;
  n_ = 0;
  thr_ = 0.f;
}

void PersonalBaseline::start() {
  state_ = LEARNING_A;
  n_ = 0;
  max_dev_ = 0.f;
  for (int i = 0; i < F; ++i) m_[i] = s_[i] = 0.0;
}

bool PersonalBaseline::feed(const float* z) {
  if (state_ == LEARNING_A) {
    ++n_;
    for (int i = 0; i < F; ++i) {  // Welford
      const double d = z[i] - m_[i];
      m_[i] += d / n_;
      s_[i] += d * (z[i] - m_[i]);
    }
    if (n_ >= kLearnWindowsA) {
      for (int i = 0; i < F; ++i) {
        mean_[i] = static_cast<float>(m_[i]);
        float sd = static_cast<float>(sqrt(s_[i] / (n_ - 1)));
        sd_[i] = sd < model::kLearnSdFloor ? model::kLearnSdFloor : sd;
      }
      state_ = LEARNING_B;
      n_ = 0;
    }
    return false;
  }
  if (state_ == LEARNING_B) {
    const float d = deviation(z);
    if (d > max_dev_) max_dev_ = d;
    if (++n_ >= kLearnWindowsB) {
      thr_ = model::kLearnMargin * max_dev_;
      if (thr_ < model::kLearnMinThr) thr_ = model::kLearnMinThr;
      state_ = READY;
      return true;
    }
  }
  return false;
}

float PersonalBaseline::deviation(const float* z, int* top_feature, float* top_sigma) const {
  float s = 0.f, best = -1.f;
  int bi = 0;
  float bsig = 0.f;
  for (int i = 0; i < F; ++i) {
    const float u = (z[i] - mean_[i]) / sd_[i];
    s += u * u;
    if (fabsf(u) > best) {
      best = fabsf(u);
      bi = i;
      bsig = u;
    }
  }
  if (top_feature) *top_feature = bi;
  if (top_sigma) *top_sigma = bsig;
  return sqrtf(s / F);
}

int PersonalBaseline::progress_percent() const {
  if (state_ == READY) return 100;
  if (state_ == LEARNING_A) return (100 * n_) / (kLearnWindowsA + kLearnWindowsB);
  if (state_ == LEARNING_B) return (100 * (kLearnWindowsA + n_)) / (kLearnWindowsA + kLearnWindowsB);
  return 0;
}

uint32_t PersonalBaseline::model_hash() {
  uint32_t h = 2166136261u;  // FNV-1a of the model version string
  for (const char* p = model::kModelVersion; *p; ++p) h = (h ^ static_cast<uint8_t>(*p)) * 16777619u;
  return h;
}

void PersonalBaseline::to_blob(Blob* b) const {
  b->magic = 0x424C4E31;  // "BLN1"
  b->model_hash = model_hash();
  b->num_features = F;
  memcpy(b->mean, mean_, sizeof(mean_));
  memcpy(b->sd, sd_, sizeof(sd_));
  b->thr = thr_;
}

bool PersonalBaseline::from_blob(const Blob& b) {
  if (b.magic != 0x424C4E31 || b.num_features != F || b.model_hash != model_hash() || !(b.thr > 0.f)) return false;
  memcpy(mean_, b.mean, sizeof(mean_));
  memcpy(sd_, b.sd, sizeof(sd_));
  thr_ = b.thr;
  state_ = READY;
  return true;
}

}  // namespace motor
