// Deterministic self-test against golden vectors exported by
// scripts/export_firmware.py (same code runs on the ESP32 and on the host).
#pragma once
#include <stdint.h>

#include "features.h"
#include "inference_core.h"

namespace motor {

struct SelfTestResult {
  const char* label;
  float max_feature_err;     // |f_cpp - f_python| worst feature
  int worst_feature;
  float anomaly_score;       // computed on device from the raw window
  float anomaly_expected;
  int predicted_class;       // full on-device path (raw counts -> class)
  int expected_class;
  bool expected_anomaly;
  bool is_anomaly;
  float severity;            // severity head on the exported int8 input
  float severity_expected;
  float max_prob_err_golden_input;  // classifier on the *exported* int8 input vs host TFLite
  int input_q_mismatches;           // quantised inputs differing from host (|diff| > 1)
  bool dsp_ok, model_ok, decision_ok, pass;
  uint32_t dsp_us, model_us;
};

// Returns number of vectors; fills up to max_results entries. All pass -> *all_pass = true.
int run_selftest(FeatureExtractor& fx, Classifier& clf, SelfTestResult* results, int max_results,
                 bool* all_pass, uint32_t (*micros_fn)() = nullptr);

int golden_vector_count();
const int16_t* golden_window(int i);  // interleaved x,y,z counts, kWindowLength*3
const char* golden_label(int i);

}  // namespace motor
