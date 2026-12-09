// Non-blocking status LEDs (active high). Call update() every loop iteration.
//
//   Pattern          Green              Red
//   OFF_STATE        off                off           fan OFF recognised
//   NORMAL           on                 off
//   KNOWN_FAULT      off                on            IMBALANCE / LOOSE_MOUNT / ABNORMAL
//   ANOMALY          off                blink 4 Hz    UNKNOWN_ANOMALY
//   BOOT             alternate 2 Hz with red          initialising
//   SENSOR_ERROR     off                double-flash every 1.2 s
//   COLLECT          blink 1 Hz         off           raw data streaming
//   REPLAY           slow blink 0.5 Hz  slow blink    embedded replay / self-test source
//   LAMP_TEST        green 1 s, red 1 s, both 1 s, repeat
//   --- health tiers (v2) ---
//   HEALTHY          on                 off
//   WATCH            on                 short blink every 1 s
//   WARNING          off                on
//   CRITICAL         off                blink 4 Hz
//   LEARNING         blink 4 Hz         off           baseline being learned
#pragma once
#include <Arduino.h>

enum class LedPattern : uint8_t { OFF_STATE, NORMAL, KNOWN_FAULT, ANOMALY, BOOT, SENSOR_ERROR, COLLECT, REPLAY, LAMP_TEST, HEALTHY, WATCH, WARNING, CRITICAL, LEARNING };

class StatusLeds {
 public:
  void begin(int pin_green, int pin_red);
  void set(LedPattern p);
  LedPattern pattern() const { return pattern_; }
  void update(uint32_t now_ms);
  // Manual override for hardware testing: 0 = off, 1 = green only, 2 = red only, -1 = automatic
  void force(int mode) { forced_ = mode; }
  int forced() const { return forced_; }

 private:
  int g_ = -1, r_ = -1;
  LedPattern pattern_ = LedPattern::BOOT;
  uint32_t t0_ = 0;
  int forced_ = -1;
  void write(bool g, bool r);
};
