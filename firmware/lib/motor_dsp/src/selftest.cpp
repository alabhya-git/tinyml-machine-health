#include "selftest.h"

#include <math.h>

#include "golden_vectors.h"

namespace motor {

int golden_vector_count() { return golden::kNumVectors; }
const int16_t* golden_window(int i) { return golden::kWindows[i]; }
const char* golden_label(int i) { return golden::kLabels[i]; }

int run_selftest(FeatureExtractor& fx, Classifier& clf, SelfTestResult* results, int max_results,
                 bool* all_pass, uint32_t (*micros_fn)()) {
  bool ok_all = true;
  const int n = golden::kNumVectors < max_results ? golden::kNumVectors : max_results;
  float feats[model::kNumFeatures], z[model::kNumFeatures], probs[model::kNumClasses], sev = 0.f;
  int8_t q[model::kNumFeatures];
  for (int v = 0; v < n; ++v) {
    SelfTestResult& r = results[v];
    r.label = golden::kLabels[v];
    const uint32_t t0 = micros_fn ? micros_fn() : 0;
    fx.compute_from_counts(golden::kWindows[v], feats);
    const uint32_t t1 = micros_fn ? micros_fn() : 0;

    // 1) DSP parity against the Python reference features
    r.max_feature_err = 0.f;
    r.worst_feature = -1;
    bool dsp_ok = true;
    for (int i = 0; i < model::kNumFeatures; ++i) {
      const float e = fabsf(feats[i] - golden::kFeatures[v][i]);
      const float tol = golden::kFeatureAbsTol + golden::kFeatureRelTol * fabsf(golden::kFeatures[v][i]);
      if (e > r.max_feature_err) {
        r.max_feature_err = e;
        r.worst_feature = i;
      }
      if (e > tol) dsp_ok = false;
    }
    standardize(feats, z);
    quantize_input(z, q);
    r.input_q_mismatches = 0;
    for (int i = 0; i < model::kNumFeatures; ++i) {
      const int d = static_cast<int>(q[i]) - static_cast<int>(golden::kInputQ[v][i]);
      if (d > 1 || d < -1) ++r.input_q_mismatches;
    }
    if (r.input_q_mismatches) dsp_ok = false;

    // 2) model parity: exported int8 input -> probabilities vs host TFLite
    const uint32_t t2 = micros_fn ? micros_fn() : 0;
    clf.predict(golden::kInputQ[v], probs, &sev);
    const uint32_t t3 = micros_fn ? micros_fn() : 0;
    r.severity = sev;
    r.severity_expected = golden::kSeverity[v];
    const bool sev_ok = fabsf(sev - golden::kSeverity[v]) <= golden::kSeverityTol;
    r.max_prob_err_golden_input = 0.f;
    for (int c = 0; c < model::kNumClasses; ++c) {
      const float e = fabsf(probs[c] - golden::kProbs[v][c]);
      if (e > r.max_prob_err_golden_input) r.max_prob_err_golden_input = e;
    }
    // Class must match the host exactly; probabilities within kProbTol (the int8 head may
    // differ by 1 LSB: CMSIS-NN double rounding on the ESP32 vs single rounding on desktop TF).
    int host_best = 0, dev_best = 0;
    for (int c = 1; c < model::kNumClasses; ++c) {
      if (golden::kProbs[v][c] > golden::kProbs[v][host_best]) host_best = c;
      if (probs[c] > probs[dev_best]) dev_best = c;
    }
    const bool model_ok = r.max_prob_err_golden_input <= golden::kProbTol && host_best == dev_best && sev_ok;

    // 3) full on-device path decision
    clf.predict(q, probs, &sev);
    int best = 0;
    for (int c = 1; c < model::kNumClasses; ++c) if (probs[c] > probs[best]) best = c;
    r.predicted_class = best;
    r.expected_class = golden::kExpectedClass[v];
    r.anomaly_score = anomaly_score(z);
    r.anomaly_expected = golden::kAnomalyScore[v];
    r.is_anomaly = r.anomaly_score > model::kAnomalyThreshold;
    r.expected_anomaly = golden::kExpectedAnomaly[v];
    const bool anomaly_ok = r.is_anomaly == r.expected_anomaly &&
                            fabsf(r.anomaly_score - r.anomaly_expected) <= golden::kAnomalyAbsTol;
    r.decision_ok = (best == r.expected_class) && anomaly_ok;
    r.dsp_ok = dsp_ok;
    r.model_ok = model_ok;
    r.pass = dsp_ok && model_ok && r.decision_ok;
    r.dsp_us = t1 - t0;
    r.model_us = t3 - t2;
    if (!r.pass) ok_all = false;
  }
  if (all_pass) *all_pass = ok_all;
  return n;
}

}  // namespace motor
