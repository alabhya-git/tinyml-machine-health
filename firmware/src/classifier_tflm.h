// TensorFlow Lite Micro backend: runs classifier_int8.tflite (embedded as
// model_data.h) with an op resolver containing only FULLY_CONNECTED (multi-task head, softmax in C).
#pragma once
#include "app_config.h"
#include "inference_core.h"

#if INFERENCE_BACKEND_TFLM
class TflmClassifier : public motor::Classifier {
 public:
  bool begin() override;
  bool predict(const int8_t* input_q, float* probs, float* severity) override;
  const char* name() const override { return "tflm-int8"; }
  size_t arena_used_bytes() const override { return arena_used_; }
  const char* last_error() const override { return error_; }

 private:
  size_t arena_used_ = 0;
  const char* error_ = "";
};
#endif
