#include "acquisition.h"

#include "model_params.h"

bool Acquisition::begin(Adxl345* sensor) {
  sensor_ = sensor;
  init_sensor();
  BaseType_t ok = xTaskCreatePinnedToCore(task_entry, "acq", ACQ_TASK_STACK, this, ACQ_TASK_PRIORITY, nullptr,
                                          ACQ_TASK_CORE);
  return ok == pdPASS;
}

bool Acquisition::init_sensor() {
  const SensorStatus s = sensor_->begin(PIN_ADXL_SCK, PIN_ADXL_MISO, PIN_ADXL_MOSI, PIN_ADXL_CS, ADXL_SPI_HZ,
                                        ADXL_RANGE_G, ADXL_ODR_HZ, ADXL_FIFO_WATERMARK);
  devid_.store(sensor_->last_device_id());
  status_.store(static_cast<uint8_t>(s));
  return s == SensorStatus::OK;
}

void Acquisition::task_entry(void* arg) { static_cast<Acquisition*>(arg)->task_loop(); }

void Acquisition::task_loop() {
  int64_t rate_t0 = esp_timer_get_time();
  uint32_t rate_n0 = head_.load();
  int64_t last_health = rate_t0, last_retry = rate_t0, last_sample_time = rate_t0;
  for (;;) {
    if (pause_req_.load()) {
      paused_.store(true);
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }
    paused_.store(false);
    const int64_t now = esp_timer_get_time();
    if (reinit_.exchange(false)) {
      reinits_.fetch_add(1);
      init_sensor();
      last_sample_time = now;
    }
    SensorStatus st = status();
    if (st != SensorStatus::OK && st != SensorStatus::STALLED) {
      rate_hz_.store(0.f);
      if (now - last_retry > SENSOR_RETRY_MS * 1000LL) {  // keep retrying: hot-plug friendly
        last_retry = now;
        reinits_.fetch_add(1);
        if (init_sensor()) last_sample_time = now;
      }
      vTaskDelay(pdMS_TO_TICKS(50));
      continue;
    }
    if (!enabled_.load()) {
      vTaskDelay(pdMS_TO_TICKS(20));
      continue;
    }

    // ---- drain FIFO ------------------------------------------------------------
    const uint8_t src = sensor_->int_source();
    if (src & 0x01) fifo_overruns_.fetch_add(1);
    int entries = sensor_->fifo_entries();
    if ((uint32_t)entries > max_fifo_.load()) max_fifo_.store(entries);
    if (entries >= 32) fifo_full_reads_.fetch_add(1);
    uint32_t h = head_.load(std::memory_order_relaxed);
    for (int i = 0; i < entries; ++i) {
      int16_t* s = ring_[h & (kCapacity - 1)];
      sensor_->read_xyz(s);
      if (abs(s[0]) >= model::kMaxCounts || abs(s[1]) >= model::kMaxCounts || abs(s[2]) >= model::kMaxCounts)
        clipped_.fetch_add(1);
      ++h;
    }
    if (entries > 0) {
      head_.store(h, std::memory_order_release);
      sync_index_.store(h);
      sync_time_us_.store(esp_timer_get_time());
      last_sample_time = now;
      if (st == SensorStatus::STALLED) status_.store(static_cast<uint8_t>(SensorStatus::OK));
    } else if (now - last_sample_time > 500000) {  // no data for 0.5 s
      status_.store(static_cast<uint8_t>(SensorStatus::STALLED));
    }

    // ---- effective sample rate --------------------------------------------------
    if (now - rate_t0 >= 1000000) {
      rate_hz_.store((h - rate_n0) * 1e6f / static_cast<float>(now - rate_t0));
      rate_t0 = now;
      rate_n0 = h;
    }
    // ---- health check: device still answering? -----------------------------------
    if (now - last_health > SENSOR_HEALTH_CHECK_MS * 1000LL) {
      last_health = now;
      const uint8_t id = sensor_->read_device_id();
      devid_.store(id);
      if (id != adxl::DEVID_EXPECTED)
        status_.store(static_cast<uint8_t>(id == 0x00 || id == 0xFF ? SensorStatus::NOT_DETECTED
                                                                    : SensorStatus::BAD_DEVICE_ID));
      else if (status() == SensorStatus::STALLED) {
        reinit_.store(true);  // device answers but produces no data -> reconfigure
      }
    }
    vTaskDelay(pdMS_TO_TICKS(ACQ_POLL_MS));
  }
}

bool Acquisition::copy_window_g(uint32_t start, int n, float* x, float* y, float* z) const {
  const uint32_t h = head();
  if (h - start > kCapacity || h - start < static_cast<uint32_t>(n)) return false;
  for (int i = 0; i < n; ++i) {
    const int16_t* s = ring_[(start + i) & (kCapacity - 1)];
    x[i] = static_cast<float>(s[0]) * model::kLsbG;
    y[i] = static_cast<float>(s[1]) * model::kLsbG;
    z[i] = static_cast<float>(s[2]) * model::kLsbG;
  }
  // re-check: producer may have lapped us while copying
  return head() - start <= kCapacity;
}

int Acquisition::read_counts(uint32_t* cursor, int16_t* xyz, int max_samples, uint32_t* lost) const {
  const uint32_t h = head();
  if (h - *cursor > kCapacity) {
    const uint32_t skip = (h - *cursor) - kCapacity + 64;  // jump forward, leave margin
    if (lost) *lost += skip;
    *cursor += skip;
  }
  int n = static_cast<int>(h - *cursor);
  if (n > max_samples) n = max_samples;
  for (int i = 0; i < n; ++i) {
    const int16_t* s = ring_[(*cursor + i) & (kCapacity - 1)];
    xyz[3 * i] = s[0];
    xyz[3 * i + 1] = s[1];
    xyz[3 * i + 2] = s[2];
  }
  *cursor += n;
  return n;
}

bool Acquisition::latest(int16_t* xyz) const {
  const uint32_t h = head();
  if (h == 0) return false;
  const int16_t* s = ring_[(h - 1) & (kCapacity - 1)];
  xyz[0] = s[0];
  xyz[1] = s[1];
  xyz[2] = s[2];
  return true;
}

void Acquisition::sync_point(uint32_t* index, int64_t* t_us) const {
  *index = sync_index_.load();
  *t_us = sync_time_us_.load();
}

AcqStats Acquisition::stats() const {
  AcqStats s;
  s.samples_total = head();
  s.fifo_overruns = fifo_overruns_.load();
  s.fifo_full_reads = fifo_full_reads_.load();
  s.clipped_samples = clipped_.load();
  s.max_fifo_entries = max_fifo_.load();
  s.sensor_reinits = reinits_.load();
  s.measured_rate_hz = rate_hz_.load();
  s.status = status();
  s.device_id = devid_.load();
  return s;
}
