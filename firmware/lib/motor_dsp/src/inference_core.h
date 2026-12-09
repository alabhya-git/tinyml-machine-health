// Scaler, K-means anomaly score, input quantisation, classifier interface,
// built-in INT8 MLP engine and decision smoothing. Portable C++11.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "model_params.h"

namespace motor {

// z = (f - mean) / std   (constants exported from the training scaler)
void standardize(const float* features, float* z);

// min_k ||z - c_k||_2 over the exported K-means centroids
float anomaly_score(const float* z, int* nearest = nullptr);

// q = clamp(round_half_even(z / scale) + zero_point, -128, 127)  (== numpy rint)
void quantize_input(const float* z, int8_t* q);

void softmax(const float* logits, float* probs, int n);

// Multi-task head (kNumOutputs = kNumClasses + 1, dequantised):
//   probs = softmax(head[0..K-1]),  severity = clamp(head[K] / kSeverityScale, 0, 1)
void split_head(const float* head, float* probs, float* severity);

// ---------------------------------------------------------------- classifier
class Classifier {
 public:
  virtual ~Classifier() {}
  virtual bool begin() = 0;
  // int8 quantised standardised features -> class probabilities + severity in [0,1]
  virtual bool predict(const int8_t* input_q, float* probs, float* severity) = 0;
  virtual const char* name() const = 0;
  virtual size_t arena_used_bytes() const { return 0; }
  virtual const char* last_error() const { return ""; }
};

// Dependency-free integer engine: exact C++ port of src/models/int8_reference.py
// (TFLite reference int8 FULLY_CONNECTED; softmax + severity split done in float).
class BuiltinInt8Classifier : public Classifier {
 public:
  bool begin() override;
  bool predict(const int8_t* input_q, float* probs, float* severity) override;
  const char* name() const override { return "builtin-int8"; }
  // raw int8 logits (before softmax) of the last predict()
  const int8_t* logits_q() const { return logits_; }
  void run_layers(const int8_t* input_q, int8_t* logits_out);

 private:
  int8_t buf_a_[64];
  int8_t buf_b_[64];
  int8_t logits_[model::kNumOutputs];
};

int32_t multiply_by_quantized_multiplier(int32_t x, int32_t multiplier, int shift);

// ------------------------------------------------------------ decision logic
// State codes: 0..kNumClasses-1 = known class, kUnknownState = anomaly.
static const int kUnknownState = model::kNumClasses;

inline int raw_state(int predicted_class, bool is_anomaly) {
  return is_anomaly ? kUnknownState : predicted_class;
}

const char* state_name(int state);

class DecisionSmoother {
 public:
  static const int kMaxWindow = 16;
  explicit DecisionSmoother(int window = model::kSmoothingWindow, int min_votes = model::kMinVotes);
  void reset();
  int update(int raw);
  int final_state() const { return final_; }

 private:
  int window_, min_votes_;
  int hist_[kMaxWindow];
  int count_ = 0;
  int final_ = -1;
};

}  // namespace motor
