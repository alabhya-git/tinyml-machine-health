// Minimal register-level ADXL345 driver, 4-wire SPI (mode 3).
// Register map and bit definitions: Analog Devices ADXL345 data sheet, Rev. G
// (Table 19 register map; SPI timing: CPOL=1, CPHA=1, max 5 MHz; bit7 = R/W,
// bit6 = multi-byte).
#pragma once
#include <Arduino.h>
#include <SPI.h>

namespace adxl {
static const uint8_t REG_DEVID = 0x00;        // reads 0xE5
static const uint8_t REG_OFSX = 0x1E;
static const uint8_t REG_BW_RATE = 0x2C;      // D4 LOW_POWER, D3:D0 rate code
static const uint8_t REG_POWER_CTL = 0x2D;    // D3 Measure
static const uint8_t REG_INT_ENABLE = 0x2E;
static const uint8_t REG_INT_SOURCE = 0x30;   // D7 DATA_READY, D1 Watermark, D0 Overrun
static const uint8_t REG_DATA_FORMAT = 0x31;  // D6 SPI(0=4-wire), D3 FULL_RES, D1:D0 range
static const uint8_t REG_DATAX0 = 0x32;       // X0,X1,Y0,Y1,Z0,Z1 little-endian
static const uint8_t REG_FIFO_CTL = 0x38;     // D7:D6 mode (10 = stream), D4:D0 samples
static const uint8_t REG_FIFO_STATUS = 0x39;  // D5:D0 entries
static const uint8_t DEVID_EXPECTED = 0xE5;
}  // namespace adxl

enum class SensorStatus : uint8_t {
  NOT_INITIALISED,
  OK,
  NOT_DETECTED,    // DEVID read 0x00/0xFF: no response (power, MISO, CS, SCK wiring)
  BAD_DEVICE_ID,   // responds, but not 0xE5 (wrong chip, MOSI/SDA wiring, noise)
  CONFIG_FAILED,   // register read-back mismatch after configuration
  STALLED,         // configured but no new samples arriving
};

const char* sensor_status_name(SensorStatus s);

class Adxl345 {
 public:
  // range_g: 2/4/8/16. odr_hz: 100/200/400/800/1600/3200.
  SensorStatus begin(int sck, int miso, int mosi, int cs, uint32_t spi_hz, int range_g, int odr_hz,
                     int fifo_watermark);
  uint8_t read_device_id();
  uint8_t read_reg(uint8_t reg);
  void write_reg(uint8_t reg, uint8_t value);
  int fifo_entries();
  uint8_t int_source();
  void read_xyz(int16_t* xyz);  // one FIFO entry (pops it)
  void standby();
  void release_bus();  // detach SPI from the pins (PINTEST); next begin() re-attaches
  uint8_t last_device_id() const { return last_devid_; }
  uint8_t data_format() const { return data_format_; }
  uint8_t bw_rate() const { return bw_rate_; }

 private:
  SPIClass* spi_ = nullptr;
  SPISettings settings_;
  int cs_ = -1;
  bool bus_started_ = false;
  uint8_t last_devid_ = 0;
  uint8_t data_format_ = 0, bw_rate_ = 0;
};
