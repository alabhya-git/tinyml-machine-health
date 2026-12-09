#include "inference_core.h"

#include <math.h>

#include "int8_mlp_params.h"

namespace motor {

void standardize(const float* f, float* z) {
  for (int i = 0; i < model::kNumFeatures; ++i) z[i] = (f[i] - model::kFeatureMean[i]) / model::kFeatureStd[i];
}

float anomaly_score(const float* z, int* nearest) {
  float best = 3.4e38f;
  int best_k = 0;
  for (int k = 0; k < model::kNumCentroids; ++k) {
    float d2 = 0.f;
    for (int i = 0; i < model::kNumFeatures; ++i) {
      const float d = z[i] - model::kCentroids[k][i];
      d2 += d * d;
    }
    if (d2 < best) {
      best = d2;
      best_k = k;
    }
  }
  if (nearest) *nearest = best_k;
  return sqrtf(best);
}

void quantize_input(const float* z, int8_t* q) {
  for (int i = 0; i < model::kNumFeatures; ++i) {
    long v = lrintf(z[i] / model::kInputScale) + model::kInputZeroPoint;  // half-to-even
    if (v < -128) v = -128;
    if (v > 127) v = 127;
    q[i] = static_cast<int8_t>(v);
  }
}

void softmax(const float* logits, float* probs, int n) {
  float mx = logits[0];
  for (int i = 1; i < n; ++i) if (logits[i] > mx) mx = logits[i];
  float sum = 0.f;
  for (int i = 0; i < n; ++i) {
    probs[i] = expf(logits[i] - mx);
    sum += probs[i];
  }
  for (int i = 0; i < n; ++i) probs[i] /= sum;
}

void split_head(const float* head, float* probs, float* severity) {
  softmax(head, probs, model::kNumClasses);
  float s = head[model::kNumClasses] / model::kSeverityScale;
  *severity = s < 0.f ? 0.f : (s > 1.f ? 1.f : s);
}

// ---------------------------------------------------- integer requantisation
namespace {
int32_t srdhm(int32_t a, int32_t b) {
  const bool overflow = a == b && a == INT32_MIN;
  const int64_t ab = static_cast<int64_t>(a) * static_cast<int64_t>(b);
  const int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
  const int32_t hi = static_cast<int32_t>((ab + nudge) / (1LL << 31));  // truncating division
  return overflow ? INT32_MAX : hi;
}
int32_t rounding_divide_by_pot(int32_t x, int exponent) {
  const int32_t mask = static_cast<int32_t>((1LL << exponent) - 1);
  const int32_t remainder = x & mask;
  const int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> exponent) + (remainder > threshold ? 1 : 0);
}
}  // namespace

int32_t multiply_by_quantized_multiplier(int32_t x, int32_t multiplier, int shift) {
  const int left = shift > 0 ? shift : 0;
  const int right = shift > 0 ? 0 : -shift;
  return rounding_divide_by_pot(srdhm(x * (1 << left), multiplier), right);
}

bool BuiltinInt8Classifier::begin() {
  for (int l = 0; l < mlp::kNumLayers; ++l)
    if (mlp::kLayers[l].out_dim > 64 || mlp::kLayers[l].in_dim > 64) return false;
  return mlp::kLayers[0].in_dim == model::kNumFeatures &&
         mlp::kLayers[mlp::kNumLayers - 1].out_dim == model::kNumOutputs;
}

void BuiltinInt8Classifier::run_layers(const int8_t* input_q, int8_t* logits_out) {
  const int8_t* in = input_q;
  int8_t* bufs[2] = {buf_a_, buf_b_};
  for (int l = 0; l < mlp::kNumLayers; ++l) {
    const mlp::Layer& L = mlp::kLayers[l];
    int8_t* out = (l == mlp::kNumLayers - 1) ? logits_out : bufs[l & 1];
    for (int o = 0; o < L.out_dim; ++o) {
      int32_t acc = L.bias[o];
      const int8_t* w = L.weights + o * L.in_dim;
      for (int i = 0; i < L.in_dim; ++i) acc += (static_cast<int32_t>(in[i]) - L.input_zero_point) * w[i];
      int32_t v = multiply_by_quantized_multiplier(acc, L.multiplier[o], L.shift[o]) + L.output_zero_point;
      if (v < L.act_min) v = L.act_min;
      if (v > L.act_max) v = L.act_max;
      out[o] = static_cast<int8_t>(v);
    }
    in = out;
  }
}

bool BuiltinInt8Classifier::predict(const int8_t* input_q, float* probs, float* severity) {
  run_layers(input_q, logits_);
  float head[model::kNumOutputs];
  for (int c = 0; c < model::kNumOutputs; ++c)
    head[c] = (static_cast<float>(logits_[c]) - mlp::kLogitsZeroPoint) * mlp::kLogitsScale;
  split_head(head, probs, severity);
  return true;
}

// ------------------------------------------------------------ decisions
const char* state_name(int state) {
  if (state >= 0 && state < model::kNumClasses) return model::kClassNames[state];
  if (state == kUnknownState) return model::kUnknownStateName;
  return "INIT";
}

DecisionSmoother::DecisionSmoother(int window, int min_votes)
    : window_(window < 1 ? 1 : (window > kMaxWindow ? kMaxWindow : window)), min_votes_(min_votes) {}

void DecisionSmoother::reset() {
  count_ = 0;
  final_ = -1;
}

int DecisionSmoother::update(int raw) {
  if (count_ < window_) {
    hist_[count_++] = raw;
  } else {
    for (int i = 1; i < window_; ++i) hist_[i - 1] = hist_[i];
    hist_[window_ - 1] = raw;
  }
  int best = -1, best_count = 0, best_last = -1;
  for (int i = 0; i < count_; ++i) {
    const int s = hist_[i];
    int c = 0, last = -1;
    for (int j = 0; j < count_; ++j)
      if (hist_[j] == s) {
        ++c;
        last = j;
      }
    if (c > best_count || (c == best_count && last > best_last)) {
      best = s;
      best_count = c;
      best_last = last;
    }
  }
  if (best_count >= min_votes_) final_ = best;
  else if (final_ < 0) final_ = raw;
  return final_;
}

}  // namespace motor
