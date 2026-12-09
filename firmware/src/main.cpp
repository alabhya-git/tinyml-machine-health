// =============================================================================
// TinyML Motor Condition Monitor - ESP32-S3 + ADXL345 (SPI) + SSD1306 + LEDs
//
// Modes (switch with serial commands, see docs/serial_protocol.md):
//   INFER    live ADXL345 -> features -> INT8 model -> anomaly -> OLED/LEDs/JSON
//   COLLECT  raw sample streaming for dataset recording (no inference)
//   DIAG     hardware diagnostic: chip info, I2C scan, sensor registers, lamp test
//   REPLAY   embedded golden windows fed through the full pipeline (no sensor needed)
//   STREAM   hardware-in-the-loop: the laptop streams recorded machine vibration
//            (ADXL345-format counts) over USB into the SAME pipeline; the ESP32 does
//            all DSP + ML and reports back (scripts/stream_eval.py, dashboard)
//   IDLE     acquisition paused
//   SELFTEST (one-shot command) golden-vector parity test, then back to previous mode
//   LEARN    (one-shot) learn THIS machine's normal on the device (~19 s), saved to flash
//   DEMO     built-in demo story from flash (held-out recordings), no laptop needed
//
// BOOT button (GPIO0) after start-up: short press = LIVE <-> DEMO, long press (>1.5 s) in LIVE = LEARN.
//
// Per window: fault class + severity (multi-task INT8 net), K-means unknown-fault score,
// health 0-100 with HEALTHY/WATCH/WARNING/CRITICAL tiers, top reason, 1x speed.
// All inference runs locally; the laptop is optional.
// =============================================================================
#include <Arduino.h>
#include <Preferences.h>
#include <Wire.h>
#include <esp_chip_info.h>

#include "acquisition.h"
#include "adxl345.h"
#include "app_config.h"
#include "classifier_tflm.h"
#include "display.h"
#include "features.h"
#include "health.h"
#include "inference_core.h"
#include "leds.h"
#include "model_params.h"
#include "selftest.h"
#include "demo_story.h"

#ifndef SENSOR_RATE_TEST_BUILD  // test builds stream raw data at another ODR (COLLECT only)
static_assert(ADXL_ODR_HZ == model::kSampleRateHzInt,
              "ADXL_ODR_HZ differs from the model's sample rate - retrain or change app_config.h");
#endif
static_assert(model::kWindowLength <= motor::Fft::kMaxN, "window too long for FFT buffers");

enum class Mode : uint8_t { INFER, COLLECT, DIAG, REPLAY, STREAM, DEMO, IDLE };
static const char* mode_name(Mode m) {
  switch (m) {
    case Mode::INFER: return "INFER";
    case Mode::COLLECT: return "COLLECT";
    case Mode::DIAG: return "DIAG";
    case Mode::REPLAY: return "REPLAY";
    case Mode::STREAM: return "STREAM";
    case Mode::DEMO: return "DEMO";
    case Mode::IDLE: return "IDLE";
  }
  return "?";
}

// ------------------------------------------------------------------ globals
static Adxl345 g_sensor;
static Acquisition g_acq;
static StatusDisplay g_display;
static StatusLeds g_leds;
static motor::FeatureExtractor g_fx;
#if INFERENCE_BACKEND_TFLM
static TflmClassifier g_tflm;
#endif
static motor::BuiltinInt8Classifier g_builtin;
static motor::Classifier* g_clf = nullptr;
static bool g_clf_ok = false;
static motor::DecisionSmoother g_smoother;
static motor::HealthTracker g_health;
static motor::PersonalBaseline g_base;
static Preferences g_prefs;

// STREAM mode input ring (ADXL345 counts sent by the laptop)
static const uint32_t kStreamCap = STREAM_CAPACITY;
static_assert((STREAM_CAPACITY & (STREAM_CAPACITY - 1)) == 0, "STREAM_CAPACITY must be a power of two");
static_assert(STREAM_CAPACITY >= 2 * model::kWindowLength, "STREAM_CAPACITY too small");
static int16_t g_stream[STREAM_CAPACITY][3];
static uint32_t g_stream_head = 0, g_stream_next = 0;  // absolute sample counters
static uint32_t g_stream_overflows = 0, g_stream_bad_lines = 0;
static char g_stream_tag[48] = "";
static uint32_t g_demo_stage = 0, g_demo_window = 0, g_last_demo_ms = 0;
static const char* g_demo_title = nullptr;  // shown on the OLED reason line in DEMO

static Mode g_mode = Mode::INFER;
static bool g_raw_in_infer = false;  // "RAW ON": also stream raw samples while inferring
static float g_wx[model::kWindowLength], g_wy[model::kWindowLength], g_wz[model::kWindowLength];
static uint32_t g_next_start = 0;       // ring index of the next inference window
static uint32_t g_raw_cursor = 0;       // ring index of the next raw sample to stream
static uint32_t g_dropped = 0;          // samples skipped by the consumer (overwritten)
static uint32_t g_window_index = 0;
static uint32_t g_replay_step = 0, g_last_replay_ms = 0;
static uint32_t g_last_status_ms = 0, g_last_diag_ms = 0;

// ------------------------------------------------------------------ serial
static bool serial_ok() {
#if ARDUINO_USB_CDC_ON_BOOT
  return static_cast<bool>(Serial);  // native USB: skip output if no host is listening
#else
  return true;
#endif
}
static void emit(const char* line) {
  if (serial_ok()) Serial.println(line);
}
static uint32_t micros32() { return static_cast<uint32_t>(micros()); }

static void json_escape_copy(char* dst, size_t n, const char* src) {
  size_t j = 0;
  for (size_t i = 0; src[i] && j + 2 < n; ++i) {
    if (src[i] == '"' || src[i] == '\\') dst[j++] = '\\';
    dst[j++] = src[i];
  }
  dst[j] = 0;
}

// ------------------------------------------------------------------ info / status
static void emit_info() {
  esp_chip_info_t chip;
  esp_chip_info(&chip);
  const AcqStats st = g_acq.stats();
  char buf[1400];
  int o = snprintf(buf, sizeof(buf),
      "{\"type\":\"info\",\"device\":\"%s\",\"firmware_version\":\"%s\",\"chip\":\"%s\",\"chip_revision\":%d,"
      "\"cores\":%d,\"cpu_mhz\":%lu,\"flash_bytes\":%lu,\"psram_found\":%s,\"psram_bytes\":%lu,"
      "\"free_heap\":%lu,\"min_free_heap\":%lu,\"sketch_bytes\":%lu,\"free_sketch_bytes\":%lu,\"sdk\":\"%s\","
      "\"model_version\":\"%s\",\"trained_on\":\"%s\",\"synthetic_only_model\":%s,\"backend\":\"%s\","
      "\"backend_ok\":%s,\"backend_error\":\"%s\",\"tensor_arena_bytes\":%d,\"tensor_arena_used\":%u,"
      "\"sample_rate_hz\":%.1f,\"window_length\":%d,\"hop_length\":%d,\"num_features\":%d,\"class_names\":[",
      DEVICE_NAME, FIRMWARE_VERSION, ESP.getChipModel(), (int)ESP.getChipRevision(), chip.cores,
      (unsigned long)ESP.getCpuFreqMHz(), (unsigned long)ESP.getFlashChipSize(), psramFound() ? "true" : "false",
      (unsigned long)ESP.getPsramSize(), (unsigned long)ESP.getFreeHeap(), (unsigned long)ESP.getMinFreeHeap(),
      (unsigned long)ESP.getSketchSize(), (unsigned long)ESP.getFreeSketchSpace(), ESP.getSdkVersion(),
      model::kModelVersion, model::kTrainedOn, model::kTrainedOnSyntheticOnly ? "true" : "false",
      g_clf ? g_clf->name() : "none", g_clf_ok ? "true" : "false", g_clf ? g_clf->last_error() : "",
#if INFERENCE_BACKEND_TFLM
      TFLM_ARENA_BYTES,
#else
      0,
#endif
      g_clf ? (unsigned)g_clf->arena_used_bytes() : 0u, model::kSampleRateHz, model::kWindowLength,
      model::kHopLength, model::kNumFeatures);
  for (int c = 0; c < model::kNumClasses; ++c) o += snprintf(buf + o, sizeof(buf) - o, "%s\"%s\"", c ? "," : "", model::kClassNames[c]);
  o += snprintf(buf + o, sizeof(buf) - o,
      "],\"unknown_state\":\"%s\",\"anomaly_threshold\":%.4f,\"sensor_status\":\"%s\",\"sensor_device_id\":\"0x%02X\","
      "\"sensor_range_g\":%d,\"sensor_odr_hz\":%d,\"spi_hz\":%d,\"oled\":%s,\"oled_address\":\"0x%02X\","
      "\"pins\":{\"adxl_sck\":%d,\"adxl_mosi_sda\":%d,\"adxl_miso_sdo\":%d,\"adxl_cs\":%d,\"oled_sda\":%d,"
      "\"oled_scl\":%d,\"led_green\":%d,\"led_red\":%d},\"mode\":\"%s\"}",
      model::kUnknownStateName, model::kAnomalyThreshold, sensor_status_name(st.status), st.device_id, ADXL_RANGE_G,
      ADXL_ODR_HZ, ADXL_SPI_HZ, g_display.ok() ? "true" : "false", g_display.address(), PIN_ADXL_SCK, PIN_ADXL_MOSI,
      PIN_ADXL_MISO, PIN_ADXL_CS, PIN_OLED_SDA, PIN_OLED_SCL, PIN_LED_GREEN, PIN_LED_RED, mode_name(g_mode));
  emit(buf);
}

static bool rate_ok(float rate) {
  return rate <= 0.f || fabsf(rate - model::kSampleRateHz) <= SAMPLE_RATE_TOLERANCE * model::kSampleRateHz;
}

static const char* sensor_label(const AcqStats& st) {
  if (st.status != SensorStatus::OK) return sensor_status_name(st.status);
  if (!rate_ok(st.measured_rate_hz)) return "RATE_MISMATCH";
  if (st.fifo_overruns) return "OK_WITH_OVERRUNS";
  return "OK";
}

static void emit_status() {
  const AcqStats st = g_acq.stats();
  uint32_t sync_idx;
  int64_t sync_us;
  g_acq.sync_point(&sync_idx, &sync_us);
  char buf[520];
  snprintf(buf, sizeof(buf),
      "{\"type\":\"status\",\"timestamp_ms\":%lu,\"mode\":\"%s\",\"sensor_status\":\"%s\",\"device_id\":\"0x%02X\","
      "\"sample_rate_hz\":%.2f,\"samples_total\":%lu,\"sync_index\":%lu,\"sync_time_us\":%lld,"
      "\"dropped_samples\":%lu,\"fifo_overruns\":%lu,\"fifo_full_reads\":%lu,\"max_fifo_entries\":%lu,"
      "\"clipped_samples\":%lu,\"sensor_reinits\":%lu,\"free_heap\":%lu,\"min_free_heap\":%lu,\"oled\":%s,"
      "\"raw_stream\":%s}",
      (unsigned long)millis(), mode_name(g_mode), sensor_label(st), st.device_id, st.measured_rate_hz,
      (unsigned long)st.samples_total, (unsigned long)sync_idx, (long long)sync_us, (unsigned long)g_dropped,
      (unsigned long)st.fifo_overruns, (unsigned long)st.fifo_full_reads, (unsigned long)st.max_fifo_entries,
      (unsigned long)st.clipped_samples, (unsigned long)st.sensor_reinits, (unsigned long)ESP.getFreeHeap(),
      (unsigned long)ESP.getMinFreeHeap(), g_display.ok() ? "true" : "false",
      (g_mode == Mode::COLLECT || g_raw_in_infer) ? "true" : "false");
  emit(buf);
}

// ------------------------------------------------------------------ raw streaming
// R,<seq>,<n>,x,y,z,x,y,z,...*HH   (counts; HH = XOR of all chars before '*')
static void stream_raw() {
  if (!serial_ok()) {
    g_raw_cursor = g_acq.head();
    return;
  }
  static int16_t xyz[ADXL_FIFO_WATERMARK * 3 * 2];
  static char line[ADXL_FIFO_WATERMARK * 2 * 3 * 7 + 48];
  for (int guard = 0; guard < 8; ++guard) {
    const uint32_t seq = g_raw_cursor;
    uint32_t lost = 0;
    const int n = g_acq.read_counts(&g_raw_cursor, xyz, ADXL_FIFO_WATERMARK * 2, &lost);
    g_dropped += lost;
    if (n <= 0) return;
    int o = snprintf(line, sizeof(line), "R,%lu,%d", (unsigned long)(seq + lost), n);
    for (int i = 0; i < 3 * n; ++i) o += snprintf(line + o, sizeof(line) - o, ",%d", xyz[i]);
    uint8_t cs = 0;
    for (int i = 0; i < o; ++i) cs ^= static_cast<uint8_t>(line[i]);
    snprintf(line + o, sizeof(line) - o, "*%02X", cs);
    Serial.println(line);
  }
}

// ------------------------------------------------------------------ outputs
static LedPattern pattern_for_tier(int tier) {
  switch (tier) {
    case motor::TIER_HEALTHY: return LedPattern::HEALTHY;
    case motor::TIER_WATCH: return LedPattern::WATCH;
    case motor::TIER_WARNING: return LedPattern::WARNING;
    default: return LedPattern::CRITICAL;
  }
}

struct WindowResult {
  float probs[model::kNumClasses];
  int pred;
  float severity;      // multi-task head, [0,1] of the largest trained fault size
  float score;         // K-means distance to known-condition training data
  bool anomaly;        // score > threshold -> condition unlike anything trained
  bool still;          // no vibration (sensor at rest / machine off)
  int raw_state, final_state;
  float level, level_s;
  int health, tier;
  int top_feature;     // feature that deviates most (vs nearest centroid or personal baseline)
  float top_sigma;
  float rot_hz;        // shaft speed estimate (1x)
  bool baseline_used;
  float base_ratio;    // personal deviation / personal threshold
  const char* condition;
  float dsp_ms, inf_ms, an_ms, total_ms;
};

static float personal_level(float ratio) {
  if (ratio <= 1.f) return 0.f;
  float l = (ratio - 1.f) / (model::kUnknownFullRatio - 1.f);
  l = l > 1.f ? 1.f : l;
  return l < model::kUnknownMinLevel ? model::kUnknownMinLevel : l;
}

// live = true: live ADXL345 (personal baseline + LEARN apply); false: replay/stream
static bool run_pipeline(float* x, float* y, float* z, WindowResult* r, bool live) {
  float feats[model::kNumFeatures], zs[model::kNumFeatures];
  int8_t q[model::kNumFeatures];
  const uint32_t t0 = micros32();
  g_fx.compute(x, y, z, feats);
  motor::standardize(feats, zs);
  motor::quantize_input(zs, q);
  const uint32_t t1 = micros32();
  const bool ok = g_clf_ok && g_clf->predict(q, r->probs, &r->severity);
  const uint32_t t2 = micros32();
  int nearest = 0;
  r->score = motor::anomaly_score(zs, &nearest);
  const uint32_t t3 = micros32();
  if (!ok) return false;
  r->pred = 0;
  for (int c = 1; c < model::kNumClasses; ++c) if (r->probs[c] > r->probs[r->pred]) r->pred = c;
  r->level = motor::instantaneous_level(r->pred, r->severity, r->score, model::kAnomalyThreshold, &r->anomaly);
  r->still = powf(10.f, feats[model::kRmsTotalFeatureIndex]) < model::kStillRmsG;
  r->rot_hz = model::kRotFeatureIndex >= 0 ? feats[model::kRotFeatureIndex] : 0.f;
  // explanation: largest deviation from the nearest known-condition centroid
  float best = -1.f;
  for (int i = 0; i < model::kNumFeatures; ++i) {
    const float d = zs[i] - model::kCentroids[nearest][i];
    if (fabsf(d) > best) { best = fabsf(d); r->top_feature = i; r->top_sigma = d; }
  }
  r->baseline_used = false;
  r->base_ratio = 0.f;
  if (live && g_base.state() != motor::PersonalBaseline::EMPTY && !g_base.ready()) {
    if (!r->still && g_base.feed(zs)) {  // learning finished -> persist
      motor::PersonalBaseline::Blob b;
      g_base.to_blob(&b);
      g_prefs.putBytes("base", &b, sizeof(b));
      char buf[140];
      snprintf(buf, sizeof(buf), "{\"type\":\"learn\",\"state\":\"READY\",\"threshold\":%.4f,\"saved\":true}", g_base.threshold());
      emit(buf);
      g_health.reset();
    }
  } else if (live && g_base.ready()) {
    int tf = 0;
    float ts = 0.f;
    const float dev = g_base.deviation(zs, &tf, &ts);
    r->base_ratio = dev / g_base.threshold();
    r->baseline_used = true;
    const float lp = personal_level(r->base_ratio);
    // in-domain (looks like a trained machine condition): known fault level still counts
    r->level = r->anomaly ? lp : (lp > r->level ? lp : r->level);
    if (r->base_ratio > 1.f) { r->top_feature = tf; r->top_sigma = ts; }
  }
  if (r->still) r->level = 0.f;
  r->raw_state = motor::raw_state(r->pred, r->anomaly);
  r->final_state = g_smoother.update(r->raw_state);
  r->level_s = g_health.update(r->level);
  r->health = g_health.health();
  r->tier = g_health.tier();
  if (r->still) r->condition = "NO VIBRATION";
  else if (r->baseline_used) r->condition = r->anomaly ? (r->base_ratio > 1.f ? "CHANGED" : "AS LEARNED")
                                                       : motor::state_name(r->final_state);
  else r->condition = r->final_state == motor::kUnknownState ? "UNKNOWN" : motor::state_name(r->final_state);
  r->dsp_ms = (t1 - t0) / 1000.f;
  r->inf_ms = (t2 - t1) / 1000.f;
  r->an_ms = (t3 - t2) / 1000.f;
  r->total_ms = (t3 - t0) / 1000.f;
  return true;
}

static void publish(const WindowResult& r, const char* source, const char* oled_tag, uint32_t stream_pos = 0) {
  const AcqStats st = g_acq.stats();
  const bool live = strcmp(source, "esp32-adxl345") == 0;
  const float rate = live ? st.measured_rate_hz : model::kSampleRateHz;
  const bool learning = live && g_base.state() != motor::PersonalBaseline::EMPTY && !g_base.ready();
  if (learning) {
    g_leds.set(LedPattern::LEARNING);
    g_display.show_learn(g_base.progress_percent(), r.still ? "waiting: no vibration" : "keep machine in NORMAL");
  } else {
    g_leds.set(r.still ? LedPattern::OFF_STATE : pattern_for_tier(r.tier));
    const bool fault = r.pred != model::kNormalClassIndex && !r.anomaly && !r.still;
    char reason[40];
    if (g_demo_title) snprintf(reason, sizeof(reason), "true: %s", g_demo_title);
    else snprintf(reason, sizeof(reason), "%s %+.1fs", model::kFeatureShort[r.top_feature], r.top_sigma);
    g_display.show_health(motor::tier_name(r.tier), r.health, r.condition, fault ? (int)lrintf(r.severity * 100.f) : -1,
                          (int)lrintf(r.probs[r.pred] * 100.f), r.still ? 0.f : r.rot_hz, reason, oled_tag,
                          r.baseline_used);
  }
  if (!serial_ok()) return;
  char buf[1400];
  int o = snprintf(buf, sizeof(buf),
      "{\"type\":\"prediction\",\"timestamp_ms\":%lu,\"source\":\"%s\",\"device\":\"%s\",\"inference_location\":\"esp32\","
      "\"model_version\":\"%s\",\"backend\":\"%s\",\"window_index\":%lu,\"predicted_class\":\"%s\",\"probabilities\":[",
      (unsigned long)millis(), source, DEVICE_NAME, model::kModelVersion, g_clf->name(),
      (unsigned long)g_window_index, model::kClassNames[r.pred]);
  for (int c = 0; c < model::kNumClasses; ++c) o += snprintf(buf + o, sizeof(buf) - o, "%s%.4f", c ? "," : "", r.probs[c]);
  o += snprintf(buf + o, sizeof(buf) - o,
      "],\"confidence\":%.4f,\"severity\":%.4f,\"anomaly_score\":%.4f,\"anomaly_threshold\":%.4f,\"is_anomaly\":%s,"
      "\"raw_state\":\"%s\",\"final_state\":\"%s\",\"condition\":\"%s\",\"level\":%.4f,\"level_smoothed\":%.4f,"
      "\"health\":%d,\"tier\":\"%s\",\"still\":%s,\"rot_hz\":%.2f,\"top_feature\":\"%s\",\"top_sigma\":%.2f,"
      "\"baseline\":\"%s\",\"baseline_ratio\":%.3f,\"learn_progress\":%d,",
      r.probs[r.pred], r.severity, r.score, model::kAnomalyThreshold, r.anomaly ? "true" : "false",
      motor::state_name(r.raw_state), motor::state_name(r.final_state), r.condition, r.level, r.level_s, r.health,
      motor::tier_name(r.tier), r.still ? "true" : "false", r.rot_hz, model::kFeatureNames[r.top_feature], r.top_sigma,
      g_base.ready() ? "READY" : (g_base.state() == motor::PersonalBaseline::EMPTY ? "NONE" : "LEARNING"),
      r.base_ratio, g_base.progress_percent());
  if (strcmp(source, "esp32-stream") == 0)
    o += snprintf(buf + o, sizeof(buf) - o, "\"stream_tag\":\"%s\",\"stream_pos\":%lu,", g_stream_tag,
                  (unsigned long)stream_pos);
  o += snprintf(buf + o, sizeof(buf) - o,
      "\"sample_rate_hz\":%.2f,\"dropped_samples\":%lu,\"fifo_overruns\":%lu,\"clipped_samples\":%lu,"
      "\"dsp_ms\":%.3f,\"inference_ms\":%.3f,\"anomaly_ms\":%.3f,\"total_ms\":%.3f,\"sensor_status\":\"%s\","
      "\"free_heap\":%lu}",
      rate, (unsigned long)g_dropped, (unsigned long)st.fifo_overruns, (unsigned long)st.clipped_samples, r.dsp_ms,
      r.inf_ms, r.an_ms, r.total_ms, live ? sensor_label(st) : (strcmp(source, "esp32-stream") == 0 ? "STREAM" : "REPLAY"),
      (unsigned long)ESP.getFreeHeap());
  emit(buf);
}

// ------------------------------------------------------------------ modes
static void set_mode(Mode m) {
  g_mode = m;
  g_smoother.reset();
  g_health.reset();
  const uint32_t h = g_acq.head();
  g_next_start = h;  // start a fresh window from "now"
  g_raw_cursor = h;
  g_replay_step = 0;
  g_acq.set_enabled(m != Mode::IDLE && m != Mode::REPLAY && m != Mode::STREAM && m != Mode::DEMO);
  if (m == Mode::STREAM) g_stream_head = g_stream_next = 0;
  g_demo_stage = g_demo_window = 0;
  g_demo_title = nullptr;
  if (m == Mode::COLLECT) g_leds.set(LedPattern::COLLECT);
  if (m == Mode::REPLAY) g_leds.set(LedPattern::REPLAY);
  if (m == Mode::DIAG) g_leds.set(LedPattern::LAMP_TEST);
  if (m == Mode::IDLE) g_leds.set(LedPattern::OFF_STATE);
  char buf[96];
  snprintf(buf, sizeof(buf), "{\"type\":\"ack\",\"cmd\":\"MODE\",\"mode\":\"%s\"}", mode_name(m));
  emit(buf);
}

static void loop_infer() {
  const AcqStats st = g_acq.stats();
  if (st.status != SensorStatus::OK) {
    g_leds.set(LedPattern::SENSOR_ERROR);
    g_display.show_error("ADXL345:", sensor_status_name(st.status), "check SPI wiring");
    g_next_start = g_acq.head();
    return;
  }
  if (!rate_ok(st.measured_rate_hz)) {  // never feed a mismatched rate to the model
    g_leds.set(LedPattern::SENSOR_ERROR);
    char l2[24];
    snprintf(l2, sizeof(l2), "%.0f Hz (model %d)", st.measured_rate_hz, model::kSampleRateHzInt);
    g_display.show_error("SAMPLE RATE", l2, "inference paused");
    g_next_start = g_acq.head();
    return;
  }
  if (!g_clf_ok) {
    g_leds.set(LedPattern::SENSOR_ERROR);
    g_display.show_error("MODEL INIT FAIL", g_clf ? g_clf->last_error() : "-", "");
    return;
  }
  const uint32_t h = g_acq.head();
  if (h - g_next_start < static_cast<uint32_t>(model::kWindowLength)) return;
  if (h - g_next_start > Acquisition::kCapacity - model::kWindowLength) {  // fell behind: resync
    const uint32_t ns = h - model::kWindowLength;
    g_dropped += ns - g_next_start;
    g_next_start = ns;
  }
  if (!g_acq.copy_window_g(g_next_start, model::kWindowLength, g_wx, g_wy, g_wz)) {
    g_next_start = g_acq.head() - model::kWindowLength;
    return;
  }
  g_next_start += model::kHopLength;
  WindowResult r;
  if (run_pipeline(g_wx, g_wy, g_wz, &r, true)) {
    publish(r, "esp32-adxl345", "LIVE");
    ++g_window_index;
  }
}

static void loop_replay() {
  const uint32_t now = millis();
  const uint32_t hop_ms = static_cast<uint32_t>(1000.f * model::kHopLength / model::kSampleRateHz);
  if (now - g_last_replay_ms < hop_ms) return;
  g_last_replay_ms = now;
  const int v = (g_replay_step / REPLAY_REPEATS_PER_VECTOR) % motor::golden_vector_count();
  ++g_replay_step;
  const int16_t* w = motor::golden_window(v);
  for (int i = 0; i < model::kWindowLength; ++i) {
    g_wx[i] = w[3 * i] * model::kLsbG;
    g_wy[i] = w[3 * i + 1] * model::kLsbG;
    g_wz[i] = w[3 * i + 2] * model::kLsbG;
  }
  WindowResult r;
  if (run_pipeline(g_wx, g_wy, g_wz, &r, false)) {
    publish(r, "esp32-replay", "RPLY");
    ++g_window_index;
  }
}

// STREAM input line:  S,<n>,x,y,z,x,y,z,...*HH   (n samples of ADXL345 counts, HH = XOR checksum
// of every char before '*', same convention as the raw output stream)
static void parse_stream_line(char* line) {
  char* star = strrchr(line, '*');
  if (!star) { ++g_stream_bad_lines; return; }
  uint8_t cs = 0;
  for (char* p = line; p < star; ++p) cs ^= static_cast<uint8_t>(*p);
  if (strtoul(star + 1, nullptr, 16) != cs) { ++g_stream_bad_lines; return; }
  *star = 0;
  char* p = line + 2;
  const long n = strtol(p, &p, 10);
  if (n <= 0 || n > 256) { ++g_stream_bad_lines; return; }
  if (g_stream_head + n - g_stream_next > kStreamCap) {  // host sent too far ahead
    ++g_stream_overflows;
    return;
  }
  for (long i = 0; i < n; ++i) {
    int16_t* s = g_stream[(g_stream_head + i) & (kStreamCap - 1)];
    for (int a = 0; a < 3; ++a) {
      if (*p != ',') { ++g_stream_bad_lines; return; }
      s[a] = static_cast<int16_t>(strtol(p + 1, &p, 10));
    }
  }
  g_stream_head += n;
}

static void poll_serial();

static void loop_stream() {
  // one window per loop pass; the serial input is drained before and after so the
  // UART buffer never overflows while the laptop keeps sending (~6 k samples/s)
  poll_serial();
  for (int k = 0; k < 1 && g_stream_head - g_stream_next >= static_cast<uint32_t>(model::kWindowLength); ++k) {
    for (int i = 0; i < model::kWindowLength; ++i) {
      const int16_t* s = g_stream[(g_stream_next + i) & (kStreamCap - 1)];
      g_wx[i] = s[0] * model::kLsbG;
      g_wy[i] = s[1] * model::kLsbG;
      g_wz[i] = s[2] * model::kLsbG;
    }
    const uint32_t end_pos = g_stream_next + model::kWindowLength;
    g_stream_next += model::kHopLength;
    WindowResult r;
    if (run_pipeline(g_wx, g_wy, g_wz, &r, false)) {
      publish(r, "esp32-stream", "STRM", end_pos);
      ++g_window_index;
    }
    poll_serial();
  }
}

static void stream_begin(const char* tag) {
  set_mode(Mode::STREAM);
  g_stream_head = g_stream_next = 0;
  g_stream_overflows = g_stream_bad_lines = 0;
  strncpy(g_stream_tag, tag, sizeof(g_stream_tag) - 1);
  g_stream_tag[sizeof(g_stream_tag) - 1] = 0;
  for (char* p = g_stream_tag; *p; ++p) if (*p == '"' || *p == '\\') *p = '_';
  char buf[200];
  snprintf(buf, sizeof(buf), "{\"type\":\"stream\",\"event\":\"begin\",\"tag\":\"%s\",\"capacity\":%lu,\"window\":%d,\"hop\":%d}",
           g_stream_tag, (unsigned long)kStreamCap, model::kWindowLength, model::kHopLength);
  emit(buf);
}

static void stream_end() {
  char buf[220];
  snprintf(buf, sizeof(buf), "{\"type\":\"stream\",\"event\":\"end\",\"tag\":\"%s\",\"samples\":%lu,\"overflows\":%lu,\"bad_lines\":%lu}",
           g_stream_tag, (unsigned long)g_stream_head, (unsigned long)g_stream_overflows, (unsigned long)g_stream_bad_lines);
  emit(buf);
}

static void learn_start() {
  g_base.start();
  g_health.reset();
  emit("{\"type\":\"learn\",\"state\":\"LEARNING\",\"windows\":60,\"note\":\"keep the machine running normally\"}");
}

static void forget_baseline() {
  g_base.clear();
  g_prefs.remove("base");
  g_health.reset();
  emit("{\"type\":\"learn\",\"state\":\"NONE\",\"cleared\":true}");
}

// DEMO: play each built-in stage window by window at 0.64 s per decision (half speed so the
// OLED is readable); the reason line shows the ground truth of the current recording.
static void loop_demo() {
  const uint32_t now = millis();
  if (now - g_last_demo_ms < 640) return;
  g_last_demo_ms = now;
  const int per_stage = (demo::kStageSamples - model::kWindowLength) / model::kHopLength + 1;
  if (g_demo_window >= static_cast<uint32_t>(per_stage)) {
    g_demo_window = 0;
    g_demo_stage = (g_demo_stage + 1) % demo::kNumStages;
  }
  const int16_t* w = demo::kCounts[g_demo_stage] + 3 * g_demo_window * model::kHopLength;
  for (int i = 0; i < model::kWindowLength; ++i) {
    g_wx[i] = w[3 * i] * model::kLsbG;
    g_wy[i] = w[3 * i + 1] * model::kLsbG;
    g_wz[i] = w[3 * i + 2] * model::kLsbG;
  }
  ++g_demo_window;
  g_demo_title = demo::kTitle[g_demo_stage];
  WindowResult r;
  if (run_pipeline(g_wx, g_wy, g_wz, &r, false)) {
    char tag[8];
    snprintf(tag, sizeof(tag), "D%lu/%d", (unsigned long)g_demo_stage + 1, demo::kNumStages);
    publish(r, "esp32-demo", tag);
    ++g_window_index;
  }
}

// BOOT button (GPIO0, active low, free after start-up)
static void poll_button() {
  static bool down = false, long_fired = false;
  static uint32_t t_down = 0, t_last = 0;
  const uint32_t now = millis();
  if (now - t_last < 20) return;  // debounce
  t_last = now;
  const bool pressed = digitalRead(PIN_BOOT_BUTTON) == LOW;
  if (pressed && !down) { down = true; long_fired = false; t_down = now; }
  if (pressed && down && !long_fired && now - t_down > 1500) {
    long_fired = true;
    if (g_mode != Mode::INFER) set_mode(Mode::INFER);
    g_base.start();
    g_health.reset();
    emit("{\"type\":\"learn\",\"state\":\"LEARNING\",\"source\":\"button\"}");
  }
  if (!pressed && down) {
    down = false;
    if (!long_fired) {
      set_mode(g_mode == Mode::DEMO ? Mode::INFER : Mode::DEMO);
      emit(g_mode == Mode::DEMO ? "# button: built-in DEMO story" : "# button: LIVE sensor");
    }
  }
}

static void loop_collect() {
  stream_raw();
  const AcqStats st = g_acq.stats();
  if (st.status != SensorStatus::OK) {
    g_leds.set(LedPattern::SENSOR_ERROR);
    g_display.show_error("ADXL345:", sensor_status_name(st.status), "collect paused");
  } else {
    g_leds.set(LedPattern::COLLECT);
    g_display.show_collect(st.samples_total, st.measured_rate_hz, g_dropped);
  }
}

static void loop_diag() {
  const uint32_t now = millis();
  if (now - g_last_diag_ms < 100) return;  // 10 Hz decimated sample print
  g_last_diag_ms = now;
  const AcqStats st = g_acq.stats();
  int16_t s[3] = {0, 0, 0};
  const bool have = g_acq.latest(s);
  const float x = s[0] * model::kLsbG, y = s[1] * model::kLsbG, z = s[2] * model::kLsbG;
  g_display.show_diag(sensor_status_name(st.status), x, y, z, st.measured_rate_hz);
  char buf[200];
  snprintf(buf, sizeof(buf),
           "{\"type\":\"diag_sample\",\"have_data\":%s,\"x_g\":%.4f,\"y_g\":%.4f,\"z_g\":%.4f,\"x\":%d,\"y\":%d,\"z\":%d,"
           "\"norm_g\":%.4f,\"sample_rate_hz\":%.2f}",
           have ? "true" : "false", x, y, z, s[0], s[1], s[2], sqrtf(x * x + y * y + z * z), st.measured_rate_hz);
  emit(buf);
}

static void run_diagnostic_report() {
  emit("# ---------------- HARDWARE DIAGNOSTIC ----------------");
  emit_info();
  uint8_t found[16];
  const int n = g_display.scan(found, 16);
  char buf[160];
  int o = snprintf(buf, sizeof(buf), "{\"type\":\"diag\",\"i2c_devices\":[");
  for (int i = 0; i < n; ++i) o += snprintf(buf + o, sizeof(buf) - o, "%s\"0x%02X\"", i ? "," : "", found[i]);
  snprintf(buf + o, sizeof(buf) - o, "],\"oled\":%s}", g_display.ok() ? "true" : "false");
  emit(buf);
  emit("# LED lamp test running: green 1 s -> red 1 s -> both 1 s (repeats in DIAG mode)");
  emit("# Expect ~1 g magnitude at rest (norm_g); rate ~800 Hz. Send MODE INFER to leave.");
}

static void run_selftest_cmd() {
  motor::SelfTestResult res[8];
  bool pass = false;
  const bool sensor_was = g_mode != Mode::IDLE && g_mode != Mode::REPLAY;
  const int n = g_clf_ok ? motor::run_selftest(g_fx, *g_clf, res, 8, &pass, micros32) : 0;
  int n_pass = 0;
  char buf[520];
  for (int i = 0; i < n; ++i) {
    const motor::SelfTestResult& r = res[i];
    if (r.pass) ++n_pass;
    char label[64];
    json_escape_copy(label, sizeof(label), r.label);
    snprintf(buf, sizeof(buf),
        "{\"type\":\"selftest_vector\",\"label\":\"%s\",\"max_feature_err\":%.6g,\"worst_feature\":\"%s\","
        "\"input_q_mismatches\":%d,\"max_prob_err\":%.5f,\"severity\":%.4f,\"severity_expected\":%.4f,"
        "\"predicted\":\"%s\",\"expected\":\"%s\",\"anomaly_score\":%.4f,"
        "\"anomaly_expected\":%.4f,\"dsp_ok\":%s,\"model_ok\":%s,\"decision_ok\":%s,\"pass\":%s,\"dsp_us\":%lu,\"model_us\":%lu}",
        label, r.max_feature_err, r.worst_feature >= 0 ? model::kFeatureNames[r.worst_feature] : "-",
        r.input_q_mismatches, r.max_prob_err_golden_input, r.severity, r.severity_expected, model::kClassNames[r.predicted_class],
        model::kClassNames[r.expected_class], r.anomaly_score, r.anomaly_expected, r.dsp_ok ? "true" : "false",
        r.model_ok ? "true" : "false", r.decision_ok ? "true" : "false", r.pass ? "true" : "false",
        (unsigned long)r.dsp_us, (unsigned long)r.model_us);
    emit(buf);
  }
  snprintf(buf, sizeof(buf),
           "{\"type\":\"selftest\",\"pass\":%s,\"vectors\":%d,\"passed\":%d,\"backend\":\"%s\",\"backend_ok\":%s,"
           "\"model_version\":\"%s\"}",
           (pass && n > 0) ? "true" : "false", n, n_pass, g_clf ? g_clf->name() : "none", g_clf_ok ? "true" : "false",
           model::kModelVersion);
  emit(buf);
  g_display.show_selftest(pass && n > 0, n_pass, n, g_clf ? g_clf->name() : "none");
  (void)sensor_was;
  g_next_start = g_acq.head();  // self-test took time: restart windowing
  g_smoother.reset();
}


// ------------------------------------------------------------------ PINTEST
// Electrical line check without a multimeter. Each signal pin is read with the
// internal pull-DOWN and then the internal pull-UP (~45 kOhm):
//   HIGH/HIGH -> an external pull-up holds the line high: module powered + wire connected
//   LOW/LOW   -> line pulled low: module UNPOWERED (its pull-ups sit on a dead rail) or short to GND
//   LOW/HIGH  -> line floats: wire not connected / broken joint / wrong pin
static const char* classify_line(int with_pulldown, int with_pullup) {
  if (with_pulldown && with_pullup) return "HIGH: external pull-up (module powered, wire connected)";
  if (!with_pulldown && !with_pullup) return "LOW: pulled down (module unpowered, or shorted to GND)";
  if (!with_pulldown && with_pullup) return "FLOATING: nothing connected (wire/joint/pin?)";
  return "INCONSISTENT";
}

static void run_pintest() {
  struct P { int pin; const char* name; };
  const P pins[] = {{PIN_ADXL_SCK, "ADXL SCK  (GPIO12)"}, {PIN_ADXL_MOSI, "ADXL SDA  (GPIO11)"},
                    {PIN_ADXL_MISO, "ADXL SDO  (GPIO13)"}, {PIN_ADXL_CS, "ADXL CS   (GPIO10)"},
                    {PIN_OLED_SDA, "OLED SDA  (GPIO8)"},   {PIN_OLED_SCL, "OLED SCL  (GPIO9)"}};
  g_acq.set_paused(true);
  for (int i = 0; i < 50 && !g_acq.paused(); ++i) delay(5);
  g_sensor.release_bus();
  Wire.end();
  emit("# PINTEST: reading each signal line with internal pull-down, then pull-up");
  char buf[220];
  for (const P& p : pins) {
    pinMode(p.pin, INPUT_PULLDOWN);
    delay(3);
    const int lo = digitalRead(p.pin);
    pinMode(p.pin, INPUT_PULLUP);
    delay(3);
    const int hi = digitalRead(p.pin);
    pinMode(p.pin, INPUT);
    snprintf(buf, sizeof(buf), "{\"type\":\"pintest\",\"line\":\"%s\",\"gpio\":%d,\"with_pulldown\":%d,\"with_pullup\":%d,\"verdict\":\"%s\"}",
             p.name, p.pin, lo, hi, classify_line(lo, hi));
    emit(buf);
  }
  // restore buses: I2C rescans, sensor re-initialises
  g_display.begin(PIN_OLED_SDA, PIN_OLED_SCL, OLED_I2C_HZ, emit);
  g_acq.set_paused(false);
  g_acq.request_reinit();
  emit("# PINTEST done; I2C rescanned above, sensor re-initialisation requested (see next status line)");
}

// PINSCAN: find where wires actually landed. Checks every GPIO that is safe to
// probe on an ESP32-S3-WROOM (skips strapping 0/3/45/46, USB 19/20, flash/PSRAM
// 26-37, UART0 43/44, and the LED outputs 4/5) and reports non-floating pins.
static void run_pinscan() {
  static const int kPins[] = {1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 21, 38, 39, 40, 41, 42, 47, 48};
  g_acq.set_paused(true);
  for (int i = 0; i < 50 && !g_acq.paused(); ++i) delay(5);
  g_sensor.release_bus();
  Wire.end();
  emit("# PINSCAN: GPIOs with something attached (HIGH = pulled up by a powered module, LOW = pulled down)");
  char buf[200];
  int found = 0;
  for (int pin : kPins) {
    pinMode(pin, INPUT_PULLDOWN);
    delay(3);
    const int lo = digitalRead(pin);
    pinMode(pin, INPUT_PULLUP);
    delay(3);
    const int hi = digitalRead(pin);
    pinMode(pin, INPUT);
    const bool floating = (!lo && hi);
    if (!floating) ++found;
    snprintf(buf, sizeof(buf), "{\"type\":\"pinscan\",\"gpio\":%d,\"with_pulldown\":%d,\"with_pullup\":%d,\"state\":\"%s\"}",
             pin, lo, hi, floating ? "floating" : classify_line(lo, hi));
    emit(buf);
  }
  snprintf(buf, sizeof(buf), "# PINSCAN done: %d non-floating pin(s)", found);
  emit(buf);
  g_display.begin(PIN_OLED_SDA, PIN_OLED_SCL, OLED_I2C_HZ, emit);
  g_acq.set_paused(false);
  g_acq.request_reinit();
}

// ------------------------------------------------------------------ commands
static void handle_command(char* cmd) {
  if (!strncmp(cmd, "STREAM BEGIN", 12) || !strncmp(cmd, "stream begin", 12)) {  // keep the tag's case
    const char* tag = cmd + 12;
    while (*tag == ' ') ++tag;
    stream_begin(tag);
    return;
  }
  for (char* p = cmd; *p; ++p) *p = toupper(*p);
  char* end = cmd + strlen(cmd);
  while (end > cmd && (end[-1] == ' ' || end[-1] == '\r')) *--end = 0;
  if (!strcmp(cmd, "MODE INFER")) set_mode(Mode::INFER);
  else if (!strcmp(cmd, "MODE COLLECT")) set_mode(Mode::COLLECT);
  else if (!strcmp(cmd, "MODE DIAG")) { set_mode(Mode::DIAG); run_diagnostic_report(); }
  else if (!strcmp(cmd, "MODE REPLAY")) set_mode(Mode::REPLAY);
  else if (!strcmp(cmd, "MODE IDLE")) set_mode(Mode::IDLE);
  else if (!strcmp(cmd, "MODE STREAM")) stream_begin("");
  else if (!strcmp(cmd, "MODE DEMO")) set_mode(Mode::DEMO);
  else if (!strcmp(cmd, "STREAM END")) stream_end();
  else if (!strcmp(cmd, "LEARN")) { if (g_mode != Mode::INFER) set_mode(Mode::INFER); learn_start(); }
  else if (!strcmp(cmd, "FORGET")) forget_baseline();
  else if (!strcmp(cmd, "SELFTEST")) run_selftest_cmd();
  else if (!strcmp(cmd, "RAW ON")) { g_raw_in_infer = true; g_raw_cursor = g_acq.head(); emit("{\"type\":\"ack\",\"cmd\":\"RAW ON\"}"); }
  else if (!strcmp(cmd, "RAW OFF")) { g_raw_in_infer = false; emit("{\"type\":\"ack\",\"cmd\":\"RAW OFF\"}"); }
  else if (!strcmp(cmd, "INFO")) emit_info();
  else if (!strcmp(cmd, "STATUS")) emit_status();
  else if (!strcmp(cmd, "PINTEST")) run_pintest();
  else if (!strcmp(cmd, "PINSCAN")) run_pinscan();
  else if (!strcmp(cmd, "LED GREEN")) { g_leds.force(1); emit("{\"type\":\"ack\",\"cmd\":\"LED GREEN\"}"); }
  else if (!strcmp(cmd, "LED RED")) { g_leds.force(2); emit("{\"type\":\"ack\",\"cmd\":\"LED RED\"}"); }
  else if (!strcmp(cmd, "LED OFF")) { g_leds.force(0); emit("{\"type\":\"ack\",\"cmd\":\"LED OFF\"}"); }
  else if (!strcmp(cmd, "LED AUTO")) { g_leds.force(-1); emit("{\"type\":\"ack\",\"cmd\":\"LED AUTO\"}"); }
  else if (!strcmp(cmd, "REINIT")) { g_acq.request_reinit(); emit("{\"type\":\"ack\",\"cmd\":\"REINIT\"}"); }
  else if (!strcmp(cmd, "HELP") || !strcmp(cmd, "?"))
    emit("# commands: MODE INFER|COLLECT|DIAG|REPLAY|STREAM|DEMO|IDLE, STREAM BEGIN <tag>, STREAM END, S,<n>,x,y,z..*HH, LEARN, FORGET, SELFTEST, PINTEST, PINSCAN, LED GREEN|RED|OFF|AUTO, RAW ON|OFF, INFO, STATUS, REINIT, HELP");
  else if (cmd[0]) {
    char buf[140], esc[80];
    json_escape_copy(esc, sizeof(esc), cmd);
    snprintf(buf, sizeof(buf), "{\"type\":\"error\",\"msg\":\"unknown command\",\"cmd\":\"%s\"}", esc);
    emit(buf);
  }
}

static void poll_serial() {
  static char line[SERIAL_LINE_MAX];
  static size_t len = 0;
  int budget = 65536;  // bytes per call: drain everything that has arrived
  while (Serial.available() > 0 && budget-- > 0) {
    const int c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (len) {
        line[len] = 0;
        if (line[0] == 'S' && line[1] == ',') parse_stream_line(line);
        else handle_command(line);
        len = 0;
      }
    } else if (len < sizeof(line) - 1) {
      line[len++] = static_cast<char>(c);
    } else {
      len = 0;  // overlong garbage: drop
    }
  }
}

// ------------------------------------------------------------------ setup / loop
void setup() {
  Serial.setRxBufferSize(SERIAL_RX_BUFFER);
  Serial.setTxBufferSize(SERIAL_TX_BUFFER);
  Serial.begin(SERIAL_BAUD);
#if ARDUINO_USB_CDC_ON_BOOT
  Serial.setTxTimeoutMs(0);  // never block when no USB host is reading
#endif
  g_leds.begin(PIN_LED_GREEN, PIN_LED_RED);
  g_leds.set(LedPattern::BOOT);
  const uint32_t t0 = millis();
  while (millis() - t0 < 1500) g_leds.update(millis());  // time to open a serial monitor
  emit("");
  emit("# ================================================================");
  emit("# TinyML Motor Condition Monitor - ESP32-S3 firmware " FIRMWARE_VERSION);
  emit("# ================================================================");

  g_display.begin(PIN_OLED_SDA, PIN_OLED_SCL, OLED_I2C_HZ, emit);
  g_display.show_boot(model::kModelVersion, model::kTrainedOnSyntheticOnly);

  if (!g_fx.begin()) emit("{\"type\":\"error\",\"msg\":\"feature extractor init failed\"}");
#if INFERENCE_BACKEND_TFLM
  g_clf = &g_tflm;
#else
  g_clf = &g_builtin;
#endif
  g_clf_ok = g_clf->begin();
  if (!g_clf_ok) {
    char buf[160];
    snprintf(buf, sizeof(buf), "{\"type\":\"error\",\"msg\":\"classifier init failed\",\"backend\":\"%s\",\"detail\":\"%s\"}",
             g_clf->name(), g_clf->last_error());
    emit(buf);
  }
  g_builtin.begin();

  if (!g_acq.begin(&g_sensor)) emit("{\"type\":\"error\",\"msg\":\"could not start acquisition task\"}");
  g_prefs.begin("motor", false);
  {
    motor::PersonalBaseline::Blob b;
    const bool have = g_prefs.getBytes("base", &b, sizeof(b)) == sizeof(b) && g_base.from_blob(b);
    emit(have ? "# baseline: learned baseline restored from flash (FORGET to clear)"
              : "# baseline: none (send LEARN with the machine running normally)");
  }
  const AcqStats st = g_acq.stats();
  char buf[160];
  snprintf(buf, sizeof(buf), "# ADXL345: %s (DEVID=0x%02X, expected 0xE5)", sensor_status_name(st.status), st.device_id);
  emit(buf);
  if (model::kTrainedOnSyntheticOnly)
    emit("# WARNING: model trained on SYNTHETIC data only - retrain on recorded fan data before trusting outputs");
  emit_info();
  pinMode(PIN_BOOT_BUTTON, INPUT_PULLUP);
  emit("# Type HELP for commands. Booting into INFER mode. BOOT button: short = LIVE/DEMO, long = LEARN");
  set_mode(Mode::INFER);
}

void loop() {
  const uint32_t now = millis();
  poll_serial();
  switch (g_mode) {
    case Mode::INFER:
      loop_infer();
      if (g_raw_in_infer) stream_raw();
      break;
    case Mode::COLLECT: loop_collect(); break;
    case Mode::DIAG: loop_diag(); break;
    case Mode::REPLAY: loop_replay(); break;
    case Mode::STREAM: loop_stream(); break;
    case Mode::DEMO: loop_demo(); break;
    case Mode::IDLE: break;
  }
  if (now - g_last_status_ms >= 1000) {
    g_last_status_ms = now;
    emit_status();
  }
  g_leds.update(now);
  poll_button();
  delay(1);  // yield to the IDLE task / watchdog
}
