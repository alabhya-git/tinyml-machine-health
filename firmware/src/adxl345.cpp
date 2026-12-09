#include "adxl345.h"

const char* sensor_status_name(SensorStatus s) {
  switch (s) {
    case SensorStatus::NOT_INITIALISED: return "NOT_INITIALISED";
    case SensorStatus::OK: return "OK";
    case SensorStatus::NOT_DETECTED: return "NOT_DETECTED";
    case SensorStatus::BAD_DEVICE_ID: return "BAD_DEVICE_ID";
    case SensorStatus::CONFIG_FAILED: return "CONFIG_FAILED";
    case SensorStatus::STALLED: return "STALLED";
  }
  return "?";
}

static uint8_t odr_code(int odr_hz) {
  switch (odr_hz) {
    case 3200: return 0x0F;
    case 1600: return 0x0E;
    case 800: return 0x0D;
    case 400: return 0x0C;
    case 200: return 0x0B;
    case 100: return 0x0A;
    default: return 0x0D;
  }
}

static uint8_t range_code(int range_g) {
  switch (range_g) {
    case 2: return 0x00;
    case 4: return 0x01;
    case 8: return 0x02;
    case 16: return 0x03;
    default: return 0x01;
  }
}

SensorStatus Adxl345::begin(int sck, int miso, int mosi, int cs, uint32_t spi_hz, int range_g, int odr_hz,
                            int fifo_watermark) {
  cs_ = cs;
  pinMode(cs_, OUTPUT);
  digitalWrite(cs_, HIGH);
  if (!spi_) spi_ = new SPIClass(FSPI);  // GPIO 10-13 are the ESP32-S3 FSPI IOMUX pins
  if (!bus_started_) {
    spi_->begin(sck, miso, mosi, -1);
    bus_started_ = true;
  }
  settings_ = SPISettings(spi_hz, MSBFIRST, SPI_MODE3);
  delay(5);  // >1.1 ms power-on time

  last_devid_ = read_device_id();
  if (last_devid_ == 0x00 || last_devid_ == 0xFF) return SensorStatus::NOT_DETECTED;
  if (last_devid_ != adxl::DEVID_EXPECTED) return SensorStatus::BAD_DEVICE_ID;

  write_reg(adxl::REG_POWER_CTL, 0x00);                         // standby while configuring
  data_format_ = 0x08 | range_code(range_g);                    // FULL_RES, 4-wire SPI, right-justified
  bw_rate_ = odr_code(odr_hz);                                  // normal power
  write_reg(adxl::REG_DATA_FORMAT, data_format_);
  write_reg(adxl::REG_BW_RATE, bw_rate_);
  write_reg(adxl::REG_INT_ENABLE, 0x00);                        // polling, no interrupt pins
  for (uint8_t r = 0; r < 3; ++r) write_reg(adxl::REG_OFSX + r, 0x00);
  write_reg(adxl::REG_FIFO_CTL, 0x00);                          // bypass -> clears FIFO
  const uint8_t fifo = 0x80 | (fifo_watermark & 0x1F);          // stream mode
  write_reg(adxl::REG_FIFO_CTL, fifo);
  write_reg(adxl::REG_POWER_CTL, 0x08);                         // Measure
  delay(2);

  if (read_reg(adxl::REG_DATA_FORMAT) != data_format_ || read_reg(adxl::REG_BW_RATE) != bw_rate_ ||
      read_reg(adxl::REG_FIFO_CTL) != fifo || read_reg(adxl::REG_POWER_CTL) != 0x08)
    return SensorStatus::CONFIG_FAILED;
  return SensorStatus::OK;
}

uint8_t Adxl345::read_reg(uint8_t reg) {
  spi_->beginTransaction(settings_);
  digitalWrite(cs_, LOW);
  spi_->transfer(0x80 | (reg & 0x3F));
  const uint8_t v = spi_->transfer(0x00);
  digitalWrite(cs_, HIGH);
  spi_->endTransaction();
  return v;
}

void Adxl345::write_reg(uint8_t reg, uint8_t value) {
  spi_->beginTransaction(settings_);
  digitalWrite(cs_, LOW);
  spi_->transfer(reg & 0x3F);
  spi_->transfer(value);
  digitalWrite(cs_, HIGH);
  spi_->endTransaction();
}

uint8_t Adxl345::read_device_id() { return read_reg(adxl::REG_DEVID); }

int Adxl345::fifo_entries() { return read_reg(adxl::REG_FIFO_STATUS) & 0x3F; }

uint8_t Adxl345::int_source() { return read_reg(adxl::REG_INT_SOURCE); }

void Adxl345::read_xyz(int16_t* xyz) {
  uint8_t b[6];
  spi_->beginTransaction(settings_);
  digitalWrite(cs_, LOW);
  spi_->transfer(0xC0 | adxl::REG_DATAX0);  // read + multi-byte
  for (int i = 0; i < 6; ++i) b[i] = spi_->transfer(0x00);
  digitalWrite(cs_, HIGH);
  spi_->endTransaction();
  // Data sheet: >= 5 us between the end of a data read and the next FIFO access
  delayMicroseconds(5);
  xyz[0] = static_cast<int16_t>((static_cast<uint16_t>(b[1]) << 8) | b[0]);
  xyz[1] = static_cast<int16_t>((static_cast<uint16_t>(b[3]) << 8) | b[2]);
  xyz[2] = static_cast<int16_t>((static_cast<uint16_t>(b[5]) << 8) | b[4]);
}

void Adxl345::standby() { write_reg(adxl::REG_POWER_CTL, 0x00); }

void Adxl345::release_bus() {
  if (spi_ && bus_started_) spi_->end();
  bus_started_ = false;
}
