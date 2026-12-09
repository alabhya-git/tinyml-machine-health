#include "classifier_tflm.h"

#if INFERENCE_BACKEND_TFLM
#include <Chirale_TensorFlowLite.h>
#include <math.h>
#include <string.h>

#include "model_data.h"
#include "inference_core.h"
#include "model_params.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {
alignas(16) uint8_t g_arena[TFLM_ARENA_BYTES];
tflite::MicroMutableOpResolver<1> g_resolver;
tflite::MicroInterpreter* g_interp = nullptr;
TfLiteTensor* g_in = nullptr;
TfLiteTensor* g_out = nullptr;
}  // namespace

bool TflmClassifier::begin() {
  const tflite::Model* m = tflite::GetModel(g_model_data);
  if (m->version() != TFLITE_SCHEMA_VERSION) {
    error_ = "tflite schema version mismatch";
    return false;
  }
  if (g_resolver.AddFullyConnected() != kTfLiteOk) {
    error_ = "op resolver registration failed";
    return false;
  }
  static tflite::MicroInterpreter interp(m, g_resolver, g_arena, TFLM_ARENA_BYTES);
  g_interp = &interp;
  if (g_interp->AllocateTensors() != kTfLiteOk) {
    error_ = "AllocateTensors failed (increase TFLM_ARENA_BYTES)";
    return false;
  }
  arena_used_ = g_interp->arena_used_bytes();
  g_in = g_interp->input(0);
  g_out = g_interp->output(0);
  if (g_in->type != kTfLiteInt8 || g_out->type != kTfLiteInt8) {
    error_ = "model I/O is not int8";
    return false;
  }
  if (g_in->dims->data[g_in->dims->size - 1] != model::kNumFeatures ||
      g_out->dims->data[g_out->dims->size - 1] != model::kNumOutputs) {
    error_ = "model I/O shape does not match model_params.h";
    return false;
  }
  // The input quantisation in the .tflite must match what we quantise with.
  if (fabsf(g_in->params.scale - model::kInputScale) > 1e-7f || g_in->params.zero_point != model::kInputZeroPoint) {
    error_ = "input quantisation differs from model_params.h (re-export headers)";
    return false;
  }
  return true;
}

bool TflmClassifier::predict(const int8_t* input_q, float* probs, float* severity) {
  if (!g_interp) return false;
  memcpy(g_in->data.int8, input_q, model::kNumFeatures);
  if (g_interp->Invoke() != kTfLiteOk) {
    error_ = "Invoke failed";
    return false;
  }
  float head[model::kNumOutputs];
  for (int c = 0; c < model::kNumOutputs; ++c)
    head[c] = (static_cast<float>(g_out->data.int8[c]) - g_out->params.zero_point) * g_out->params.scale;
  motor::split_head(head, probs, severity);
  return true;
}
#endif
