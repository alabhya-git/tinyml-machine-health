// SSD1306 128x64 I2C OLED. Everything is a no-op if the display is absent,
// so an OLED fault never blocks acquisition or inference.
#pragma once
#include <Arduino.h>

class StatusDisplay {
 public:
  // Scans the I2C bus (prints found addresses via the callback), uses 0x3C or 0x3D.
  bool begin(int sda, int scl, uint32_t hz, void (*log)(const char*));
  bool ok() const { return ok_; }
  uint8_t address() const { return addr_; }
  int scan(uint8_t* found, int max_found);  // returns count

  void show_boot(const char* model_version, bool synthetic_model);
  void show_state(const char* state, float confidence, float anomaly, float threshold, bool anomaly_flag,
                  const char* source_tag, float rate_hz);
  void show_error(const char* line1, const char* line2, const char* line3 = "");
  void show_collect(uint32_t samples, float rate_hz, uint32_t lost);
  void show_selftest(bool pass, int n_pass, int n_total, const char* backend);
  void show_diag(const char* sensor, float x, float y, float z, float rate_hz);
  // Health screen: tier + health bar, condition (+severity), RPM estimate, top reason.
  void show_health(const char* tier, int health, const char* condition, int severity_pct, int confidence_pct,
                   float rot_hz, const char* reason, const char* source_tag, bool baseline_active);
  void show_learn(int percent, const char* phase);

 private:
  bool ok_ = false;
  uint8_t addr_ = 0;
  uint32_t last_ms_ = 0;
  bool throttle();
};
