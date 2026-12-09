// Sensor acquisition task (FreeRTOS, core 0) -> lock-free single-producer ring.
//
// Why a task: OLED refresh (~25 ms per frame over I2C), serial printing and
// inference all run in loop() on core 1. The ADXL345 FIFO holds 32 samples
// (40 ms at 800 Hz); a dedicated higher-priority task draining it every 5 ms
// makes sampling independent of everything else. The sample clock is the
// ADXL345's own ODR oscillator - we never assume "a read every 1.25 ms".
#pragma once
#include <Arduino.h>

#include <atomic>

#include "adxl345.h"
#include "app_config.h"

struct AcqStats {
  uint32_t samples_total;      // samples written into the ring since boot
  uint32_t fifo_overruns;      // ADXL345 INT_SOURCE.Overrun events (sensor-side loss)
  uint32_t fifo_full_reads;    // polls that found the FIFO completely full (loss risk)
  uint32_t clipped_samples;    // |count| >= full-scale on any axis
  uint32_t max_fifo_entries;   // high-water mark of FIFO occupancy at poll time
  uint32_t sensor_reinits;
  float measured_rate_hz;      // effective rate over the last ~1 s
  SensorStatus status;
  uint8_t device_id;
};

class Acquisition {
 public:
  static const uint32_t kCapacity = RING_CAPACITY;
  static_assert((RING_CAPACITY & (RING_CAPACITY - 1)) == 0, "RING_CAPACITY must be a power of two");

  bool begin(Adxl345* sensor);
  void set_enabled(bool on) { enabled_.store(on); }
  void request_reinit() { reinit_.store(true); }
  // Stop ALL sensor/SPI access (used by PINTEST). paused() turns true once the task is idle.
  void set_paused(bool p) { pause_req_.store(p); }
  bool paused() const { return paused_.load(); }

  // Monotonic index of the next sample to be written (= samples written so far).
  uint32_t head() const { return head_.load(std::memory_order_acquire); }

  // Copy samples [start, start+n) as g into x/y/z. False if any of them were
  // already overwritten (consumer fell more than kCapacity samples behind).
  bool copy_window_g(uint32_t start, int n, float* x, float* y, float* z) const;

  // Copy raw counts (interleaved) for streaming; advances cursor. Returns the
  // number of samples copied, adds overwritten samples to *lost.
  int read_counts(uint32_t* cursor, int16_t* xyz, int max_samples, uint32_t* lost) const;

  // Latest sample (counts) for diagnostics.
  bool latest(int16_t* xyz) const;

  AcqStats stats() const;
  SensorStatus status() const { return static_cast<SensorStatus>(status_.load()); }
  // time (esp_timer us) at which sample index `sync_index()` was read
  void sync_point(uint32_t* index, int64_t* t_us) const;

 private:
  static void task_entry(void* arg);
  void task_loop();
  bool init_sensor();

  Adxl345* sensor_ = nullptr;
  int16_t ring_[RING_CAPACITY][3];
  std::atomic<uint32_t> head_{0};
  std::atomic<bool> enabled_{true};
  std::atomic<bool> reinit_{false};
  std::atomic<bool> pause_req_{false};
  std::atomic<bool> paused_{false};
  std::atomic<uint8_t> status_{static_cast<uint8_t>(SensorStatus::NOT_INITIALISED)};
  std::atomic<uint32_t> fifo_overruns_{0}, fifo_full_reads_{0}, clipped_{0}, max_fifo_{0}, reinits_{0};
  std::atomic<float> rate_hz_{0.f};
  std::atomic<uint32_t> sync_index_{0};
  std::atomic<int64_t> sync_time_us_{0};
  std::atomic<uint8_t> devid_{0};
};
