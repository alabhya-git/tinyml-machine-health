// Host-side harness for the firmware DSP + INT8 library (no Arduino needed).
//
// Build (done automatically by tests/test_firmware_parity.py):
//   g++ -std=c++11 -O2 -msse2 -mfpmath=sse -I../../include/model -I../../lib/motor_dsp/src
//       parity_main.cpp ../../lib/motor_dsp/src/*.cpp -o parity_host
//
// Usage:
//   parity_host selftest            run the same golden-vector self-test as the ESP32
//   parity_host batch in.bin out.bin
//   parity_host smooth 0,0,4,4,1      decision smoother on a raw-state sequence
//   parity_host health p:sev:score,...  health tracker on (pred, severity, score) steps
//       in.bin : int32 n, then n * kWindowLength * 3 int16 counts (x,y,z interleaved)
//       out.bin: per window  F float features | F float z | float anomaly |
//                F int8 input_q | O int8 head_q | C float probs | float severity
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "features.h"
#include "health.h"
#include "inference_core.h"
#include "selftest.h"

using namespace motor;

static FeatureExtractor g_fx;
static BuiltinInt8Classifier g_clf;

static int run_selftest_cli() {
  SelfTestResult res[16];
  bool all_pass = false;
  const int n = run_selftest(g_fx, g_clf, res, 16, &all_pass);
  printf("{\"type\":\"selftest\",\"backend\":\"%s\",\"model_version\":\"%s\",\"vectors\":[", g_clf.name(),
         model::kModelVersion);
  for (int i = 0; i < n; ++i) {
    const SelfTestResult& r = res[i];
    printf("%s{\"label\":\"%s\",\"max_feature_err\":%.6g,\"worst_feature\":\"%s\",\"input_q_mismatches\":%d,"
           "\"max_prob_err\":%.6g,\"severity\":%.5f,\"severity_expected\":%.5f,\"pred\":\"%s\",\"expected\":\"%s\",\"anomaly\":%.5f,\"anomaly_expected\":%.5f,"
           "\"dsp_ok\":%s,\"model_ok\":%s,\"decision_ok\":%s,\"pass\":%s}",
           i ? "," : "", r.label, r.max_feature_err,
           r.worst_feature >= 0 ? model::kFeatureNames[r.worst_feature] : "-", r.input_q_mismatches,
           r.max_prob_err_golden_input, r.severity, r.severity_expected, model::kClassNames[r.predicted_class], model::kClassNames[r.expected_class],
           r.anomaly_score, r.anomaly_expected, r.dsp_ok ? "true" : "false", r.model_ok ? "true" : "false",
           r.decision_ok ? "true" : "false", r.pass ? "true" : "false");
  }
  printf("],\"pass\":%s}\n", all_pass ? "true" : "false");
  return all_pass ? 0 : 2;
}

static int run_batch(const char* in_path, const char* out_path) {
  FILE* fi = fopen(in_path, "rb");
  if (!fi) {
    fprintf(stderr, "cannot open %s\n", in_path);
    return 1;
  }
  int32_t n = 0;
  if (fread(&n, sizeof(n), 1, fi) != 1 || n < 0) return 1;
  const int N = model::kWindowLength, F = model::kNumFeatures, C = model::kNumClasses, O = model::kNumOutputs;
  std::vector<int16_t> counts(static_cast<size_t>(N) * 3);
  FILE* fo = fopen(out_path, "wb");
  if (!fo) return 1;
  float feats[model::kNumFeatures], z[model::kNumFeatures], probs[model::kNumClasses], sev = 0.f;
  int8_t q[model::kNumFeatures];
  for (int w = 0; w < n; ++w) {
    if (fread(counts.data(), sizeof(int16_t), counts.size(), fi) != counts.size()) return 1;
    g_fx.compute_from_counts(counts.data(), feats);
    standardize(feats, z);
    const float score = anomaly_score(z);
    quantize_input(z, q);
    g_clf.predict(q, probs, &sev);
    fwrite(feats, sizeof(float), F, fo);
    fwrite(z, sizeof(float), F, fo);
    fwrite(&score, sizeof(float), 1, fo);
    fwrite(q, 1, F, fo);
    fwrite(g_clf.logits_q(), 1, O, fo);
    fwrite(probs, sizeof(float), C, fo);
    fwrite(&sev, sizeof(float), 1, fo);
  }
  fclose(fi);
  fclose(fo);
  return 0;
}

// parity_host smooth 0,0,4,4,1  -> prints the smoothed final state after each raw state
static int run_smooth(const char* seq) {
  DecisionSmoother sm;
  const char* p = seq;
  bool first = true;
  while (*p) {
    char* end = nullptr;
    const long v = strtol(p, &end, 10);
    if (end == p) break;
    printf("%s%d", first ? "" : ",", sm.update(static_cast<int>(v)));
    first = false;
    p = (*end == ',') ? end + 1 : end;
  }
  printf("\n");
  return 0;
}

// parity_host health 0:0:1.2,1:0.4:2.0  -> per step: level,level_smoothed,health,tier
static int run_health(const char* seq) {
  HealthTracker ht;
  const char* p = seq;
  while (*p) {
    char* end = nullptr;
    const long pred = strtol(p, &end, 10);
    if (*end != ':') break;
    const float sev = strtof(end + 1, &end);
    if (*end != ':') break;
    const float score = strtof(end + 1, &end);
    bool unk = false;
    const float lvl = instantaneous_level(static_cast<int>(pred), sev, score, model::kAnomalyThreshold, &unk);
    const float ls = ht.update(lvl);
    printf("%.6f,%.6f,%d,%d,%d\n", lvl, ls, ht.health(), ht.tier(), unk ? 1 : 0);
    p = (*end == ',') ? end + 1 : end;
  }
  return 0;
}

int main(int argc, char** argv) {
  if (!g_fx.begin() || !g_clf.begin()) {
    fprintf(stderr, "init failed\n");
    return 1;
  }
  if (argc >= 2 && strcmp(argv[1], "selftest") == 0) return run_selftest_cli();
  if (argc >= 4 && strcmp(argv[1], "batch") == 0) return run_batch(argv[2], argv[3]);
  if (argc >= 3 && strcmp(argv[1], "smooth") == 0) return run_smooth(argv[2]);
  if (argc >= 3 && strcmp(argv[1], "health") == 0) return run_health(argv[2]);
  fprintf(stderr, "usage: %s selftest | batch in.bin out.bin | smooth 0,1,2\n", argv[0]);
  return 1;
}
