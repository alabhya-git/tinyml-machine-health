// =============================================================================
// ALL hardware pin assignments and firmware tunables live in this one file.
// Model / DSP constants are NOT here: they are generated into
// include/model/model_params.h by scripts/export_firmware.py.
// =============================================================================
#pragma once

#define FIRMWARE_VERSION "2.0.0"
#define DEVICE_NAME "esp32s3-motor-monitor"

// ---------------------------------------------------------------- pins
// ADXL345 (EVE breakout) - 4-wire SPI.  NOTE: the breakout pin labelled
// "SDA" is the SPI data INPUT (SDI / MOSI) in SPI mode, "SDO" is MISO.
#define PIN_ADXL_SCK 12   // ADXL345 SCL/SCK
#define PIN_ADXL_MOSI 11  // ADXL345 SDA (= SDI in SPI mode)
#define PIN_ADXL_MISO 13  // ADXL345 SDO
#define PIN_ADXL_CS 10    // ADXL345 CS (active low)

// SSD1306 OLED - I2C
#define PIN_OLED_SDA 8
#define PIN_OLED_SCL 9

// Status LEDs - active high: GPIO -> resistor -> LED anode, cathode -> GND
#define PIN_LED_GREEN 4
#define PIN_LED_RED 5

// BOOT button (GPIO0): strapping pin at reset, a normal input afterwards
#define PIN_BOOT_BUTTON 0

// ---------------------------------------------------------------- serial
#define SERIAL_BAUD 921600  // UART bridge; ignored by native USB CDC
#define SERIAL_TX_BUFFER 8192
#define SERIAL_RX_BUFFER 32768  // STREAM mode: laptop -> device sample lines (~2 k samples of text)
#define SERIAL_LINE_MAX 2048    // longest accepted input line (S,<n>,... with n <= 64-ish)
#define STREAM_CAPACITY 8192    // samples (power of two) buffered from the laptop in STREAM mode, 48 KB

// ---------------------------------------------------------------- sensor
// (#ifndef: a PlatformIO env may override these with -D build flags)
#ifndef ADXL_SPI_HZ
#define ADXL_SPI_HZ 5000000  // datasheet: >= 2 MHz recommended at 3200 Hz ODR; max 5 MHz
#endif
#define ADXL_RANGE_G 16      // +/-16 g, full resolution: still 3.9 mg/LSB, 13-bit
#ifndef ADXL_ODR_HZ
#define ADXL_ODR_HZ 3200     // MUST equal the model's sample rate (checked at compile time)
#endif
#define ADXL_FIFO_WATERMARK 16
#define SAMPLE_RATE_TOLERANCE 0.05f  // flag "RATE_MISMATCH" outside +/-5 %

// ---------------------------------------------------------------- acquisition
#ifndef RING_CAPACITY
#define RING_CAPACITY 8192     // samples (power of two) = 2.56 s at 3200 Hz, 48 KB
#endif
#ifndef ACQ_POLL_MS
#define ACQ_POLL_MS 2          // FIFO poll period (32-deep FIFO = 10 ms at 3200 Hz)
#endif
#define ACQ_TASK_CORE 0        // Arduino loop() runs on core 1
#define ACQ_TASK_PRIORITY 5
#define ACQ_TASK_STACK 4096
#define SENSOR_HEALTH_CHECK_MS 1000
#define SENSOR_RETRY_MS 2000

// ---------------------------------------------------------------- OLED
#define OLED_WIDTH 128
#define OLED_HEIGHT 64
#define OLED_I2C_HZ 400000
#define OLED_REFRESH_MS 250

// ---------------------------------------------------------------- inference
#define TFLM_ARENA_BYTES 16384  // measured usage is printed at boot ("arena_used")
#define REPLAY_REPEATS_PER_VECTOR 5

// Operating mode after boot. The device must work with no laptop attached,
// so the default is live inference.
#define BOOT_MODE_NAME "INFER"

#ifndef INFERENCE_BACKEND_TFLM
#define INFERENCE_BACKEND_TFLM 1
#endif
