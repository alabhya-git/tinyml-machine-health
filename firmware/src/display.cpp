#include "display.h"

#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Wire.h>

#include "app_config.h"

static Adafruit_SSD1306 g_oled(OLED_WIDTH, OLED_HEIGHT, &Wire, -1);

int StatusDisplay::scan(uint8_t* found, int max_found) {
  int n = 0;
  for (uint8_t a = 0x08; a < 0x78; ++a) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0 && n < max_found) found[n++] = a;
  }
  return n;
}

bool StatusDisplay::begin(int sda, int scl, uint32_t hz, void (*log)(const char*)) {
  Wire.begin(sda, scl, hz);
  Wire.setTimeOut(20);
  uint8_t found[16];
  const int n = scan(found, 16);
  char line[96];
  int off = snprintf(line, sizeof(line), "# I2C scan (SDA=%d SCL=%d): %d device(s)", sda, scl, n);
  for (int i = 0; i < n && off < (int)sizeof(line) - 6; ++i) off += snprintf(line + off, sizeof(line) - off, " 0x%02X", found[i]);
  if (log) log(line);
  addr_ = 0;
  for (int i = 0; i < n; ++i)
    if (found[i] == 0x3C || found[i] == 0x3D) addr_ = found[i];
  if (!addr_) {
    if (log) log("# OLED: no SSD1306 at 0x3C/0x3D - continuing without display");
    ok_ = false;
    return false;
  }
  ok_ = g_oled.begin(SSD1306_SWITCHCAPVCC, addr_);
  if (log) log(ok_ ? "# OLED: SSD1306 initialised" : "# OLED: init failed (memory?) - continuing without display");
  if (ok_) {
    g_oled.setTextColor(SSD1306_WHITE);
    g_oled.cp437(true);
  }
  return ok_;
}

bool StatusDisplay::throttle() {
  const uint32_t now = millis();
  if (now - last_ms_ < OLED_REFRESH_MS) return false;
  last_ms_ = now;
  return true;
}

void StatusDisplay::show_boot(const char* model_version, bool synthetic_model) {
  if (!ok_) return;
  g_oled.clearDisplay();
  g_oled.setTextSize(1);
  g_oled.setCursor(0, 0);
  g_oled.println("MOTOR MONITOR");
  g_oled.println("TinyML ESP32-S3");
  g_oled.println();
  g_oled.print("fw ");
  g_oled.println(FIRMWARE_VERSION);
  g_oled.println(model_version);
  if (synthetic_model) g_oled.println("model: SYNTHETIC");
  g_oled.display();
}

void StatusDisplay::show_state(const char* state, float conf, float anomaly, float thr, bool anomaly_flag,
                               const char* source_tag, float rate_hz) {
  if (!ok_ || !throttle()) return;
  g_oled.clearDisplay();
  g_oled.setTextSize(1);
  g_oled.setCursor(0, 0);
  g_oled.print("MOTOR MONITOR ");
  g_oled.println(source_tag);
  g_oled.drawFastHLine(0, 9, OLED_WIDTH, SSD1306_WHITE);
  // state in large font when it fits (10 chars at size 2 = 120 px)
  const size_t len = strlen(state);
  g_oled.setCursor(0, 14);
  if (len <= 10) {
    g_oled.setTextSize(2);
    g_oled.println(state);
  } else {
    g_oled.setTextSize(1);
    g_oled.println(state);
    g_oled.println();
  }
  g_oled.setTextSize(1);
  g_oled.setCursor(0, 34);
  g_oled.printf("CONF: %3d%%\n", (int)(conf * 100.f + 0.5f));
  g_oled.printf("ANOM: %.2f/%.2f%s\n", anomaly, thr, anomaly_flag ? " !" : "");
  g_oled.printf("FS: %.0f Hz", rate_hz);
  g_oled.display();
}

void StatusDisplay::show_error(const char* l1, const char* l2, const char* l3) {
  if (!ok_ || !throttle()) return;
  g_oled.clearDisplay();
  g_oled.setTextSize(1);
  g_oled.setCursor(0, 0);
  g_oled.println("MOTOR MONITOR");
  g_oled.drawFastHLine(0, 9, OLED_WIDTH, SSD1306_WHITE);
  g_oled.setCursor(0, 14);
  g_oled.setTextSize(2);
  g_oled.println("ERROR");
  g_oled.setTextSize(1);
  g_oled.println(l1);
  g_oled.println(l2);
  g_oled.println(l3);
  g_oled.display();
}

void StatusDisplay::show_collect(uint32_t samples, float rate_hz, uint32_t lost) {
  if (!ok_ || !throttle()) return;
  g_oled.clearDisplay();
  g_oled.setTextSize(1);
  g_oled.setCursor(0, 0);
  g_oled.println("MOTOR MONITOR");
  g_oled.drawFastHLine(0, 9, OLED_WIDTH, SSD1306_WHITE);
  g_oled.setCursor(0, 14);
  g_oled.setTextSize(2);
  g_oled.println("COLLECT");
  g_oled.setTextSize(1);
  g_oled.printf("samples %lu\n", (unsigned long)samples);
  g_oled.printf("rate %.1f Hz\n", rate_hz);
  g_oled.printf("lost %lu\n", (unsigned long)lost);
  g_oled.display();
}

void StatusDisplay::show_selftest(bool pass, int n_pass, int n_total, const char* backend) {
  if (!ok_) return;
  g_oled.clearDisplay();
  g_oled.setTextSize(1);
  g_oled.setCursor(0, 0);
  g_oled.println("SELF-TEST (golden)");
  g_oled.drawFastHLine(0, 9, OLED_WIDTH, SSD1306_WHITE);
  g_oled.setCursor(0, 16);
  g_oled.setTextSize(2);
  g_oled.println(pass ? "PASS" : "FAIL");
  g_oled.setTextSize(1);
  g_oled.printf("%d/%d vectors\n", n_pass, n_total);
  g_oled.println(backend);
  g_oled.display();
  last_ms_ = millis() + 2500;  // keep the result visible for ~2.7 s
}

void StatusDisplay::show_diag(const char* sensor, float x, float y, float z, float rate_hz) {
  if (!ok_ || !throttle()) return;
  g_oled.clearDisplay();
  g_oled.setTextSize(1);
  g_oled.setCursor(0, 0);
  g_oled.println("DIAGNOSTIC");
  g_oled.drawFastHLine(0, 9, OLED_WIDTH, SSD1306_WHITE);
  g_oled.setCursor(0, 14);
  g_oled.printf("ADXL345: %s\n", sensor);
  g_oled.printf("X %+.3f g\n", x);
  g_oled.printf("Y %+.3f g\n", y);
  g_oled.printf("Z %+.3f g\n", z);
  g_oled.printf("rate %.1f Hz", rate_hz);
  g_oled.display();
}

void StatusDisplay::show_health(const char* tier, int health, const char* condition, int severity_pct,
                                int confidence_pct, float rot_hz, const char* reason, const char* source_tag,
                                bool baseline_active) {
  // Layout (128x64): TIER large on top, health number + source tag at the right,
  // health bar, then condition and details in small text.
  if (!ok_ || !throttle()) return;
  if (health < 0) health = 0;
  if (health > 100) health = 100;
  (void)baseline_active;  // shown by the condition text (AS LEARNED / CHANGED)
  g_oled.clearDisplay();
  g_oled.setTextSize(2);
  g_oled.setCursor(0, 0);
  g_oled.print(tier);  // <= 8 chars x 12 px = 96 px
  g_oled.setTextSize(1);
  char hb[6];
  snprintf(hb, sizeof(hb), "%d", health);
  g_oled.setCursor(OLED_WIDTH - 6 * (int)strlen(hb), 0);
  g_oled.print(hb);
  char tag[6];
  strncpy(tag, source_tag, sizeof(tag) - 1);
  tag[sizeof(tag) - 1] = 0;
  g_oled.setCursor(OLED_WIDTH - 6 * (int)strlen(tag), 8);
  g_oled.print(tag);
  // health bar
  g_oled.drawRect(0, 18, OLED_WIDTH, 5, SSD1306_WHITE);
  g_oled.fillRect(1, 19, (OLED_WIDTH - 2) * health / 100, 3, SSD1306_WHITE);
  // condition (small) + details
  g_oled.setCursor(0, 26);
  g_oled.println(condition);
  g_oled.setCursor(0, 36);
  if (severity_pct >= 0) g_oled.printf("sev %3d%% conf %3d%%", severity_pct, confidence_pct);
  else g_oled.printf("conf %3d%%", confidence_pct);
  g_oled.setCursor(0, 46);
  if (rot_hz > 0.f) g_oled.printf("1x %5.1fHz %5.0frpm", rot_hz, rot_hz * 60.f);
  else g_oled.print("1x  --");
  char r[22];
  strncpy(r, reason, sizeof(r) - 1);
  r[sizeof(r) - 1] = 0;
  g_oled.setCursor(0, 56);
  g_oled.print(r);
  g_oled.display();
}

void StatusDisplay::show_learn(int percent, const char* phase) {
  if (!ok_ || !throttle()) return;
  g_oled.clearDisplay();
  g_oled.setTextSize(1);
  g_oled.setCursor(0, 0);
  g_oled.println("LEARNING BASELINE");
  g_oled.drawFastHLine(0, 9, OLED_WIDTH, SSD1306_WHITE);
  g_oled.setCursor(0, 16);
  g_oled.setTextSize(2);
  g_oled.printf("%3d%%\n", percent);
  g_oled.drawRect(0, 36, OLED_WIDTH, 8, SSD1306_WHITE);
  g_oled.fillRect(1, 37, (OLED_WIDTH - 2) * percent / 100, 6, SSD1306_WHITE);
  g_oled.setTextSize(1);
  g_oled.setCursor(0, 50);
  g_oled.print(phase);
  g_oled.display();
}
