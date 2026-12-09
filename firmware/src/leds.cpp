#include "leds.h"

void StatusLeds::begin(int pin_green, int pin_red) {
  g_ = pin_green;
  r_ = pin_red;
  pinMode(g_, OUTPUT);
  pinMode(r_, OUTPUT);
  write(false, false);
  t0_ = millis();
}

void StatusLeds::set(LedPattern p) {
  if (p != pattern_) {
    pattern_ = p;
    t0_ = millis();
  }
}

void StatusLeds::write(bool g, bool r) {
  digitalWrite(g_, g ? HIGH : LOW);
  digitalWrite(r_, r ? HIGH : LOW);
}

void StatusLeds::update(uint32_t now) {
  if (forced_ >= 0) {
    write(forced_ == 1, forced_ == 2);
    return;
  }
  const uint32_t t = now - t0_;
  switch (pattern_) {
    case LedPattern::OFF_STATE: write(false, false); break;
    case LedPattern::NORMAL: write(true, false); break;
    case LedPattern::KNOWN_FAULT: write(false, true); break;
    case LedPattern::ANOMALY: write(false, (t % 250) < 125); break;
    case LedPattern::BOOT: { const bool ph = (t % 500) < 250; write(ph, !ph); } break;
    case LedPattern::SENSOR_ERROR: { const uint32_t p = t % 1200; write(false, p < 100 || (p >= 250 && p < 350)); } break;
    case LedPattern::COLLECT: write((t % 1000) < 500, false); break;
    case LedPattern::REPLAY: { const bool on = (t % 2000) < 1000; write(on, on); } break;
    case LedPattern::HEALTHY: write(true, false); break;
    case LedPattern::WATCH: write(true, (t % 1000) < 120); break;
    case LedPattern::WARNING: write(false, true); break;
    case LedPattern::CRITICAL: write(false, (t % 250) < 125); break;
    case LedPattern::LEARNING: write((t % 250) < 125, false); break;
    case LedPattern::LAMP_TEST: { const uint32_t p = t % 3000; write(p < 1000 || p >= 2000, p >= 1000); } break;
  }
}
