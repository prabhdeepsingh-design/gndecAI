/*
 * Stage C3.4-debug — INMP441 on ESP32-S3 PRIMARY I2S0 pins (READ-ONLY, no Wi-Fi/API)
 *
 * Purpose: GPIO 4/5/6 yield all-zero reads in every I2S mode. This variant moves
 *          the mic to the ESP32-S3 primary I2S0 signal pins to rule out a pin-mux /
 *          strapping conflict on the original pins.
 *
 * Wiring (rewire these three only):
 *   VDD -> 3V3 | GND -> GND | L/R -> GND (Left)   [unchanged]
 *   SCK -> GPIO 17 (BCLK)
 *   WS  -> GPIO 18 (LRCLK)
 *   SD  -> GPIO 19 (DIN)
 *
 * Core: Arduino ESP32 3.3.7 (<ESP_I2S.h>)
 */

#include <Arduino.h>
#include <ESP_I2S.h>
#include <math.h>

static const int PIN_I2S_BCLK = 17;   // INMP441 SCK  (primary I2S0 BCLK)
static const int PIN_I2S_WS   = 18;   // INMP441 WS   (primary I2S0 WS)
static const int PIN_I2S_DIN  = 19;   // INMP441 SD   (primary I2S0 DIN)

static const size_t READ_SAMPLES = 512;

I2SClass i2s;
int32_t rawBuf[READ_SAMPLES];
bool i2sReady = false;

// 0 = 16 kHz, 32-bit, MONO LEFT (original C3.3 config)
// 1 = 16 kHz, 32-bit, STEREO BOTH
static const int MODE = 1;

static i2s_slot_mode_t modeSlot() {
  return MODE == 1 ? I2S_SLOT_MODE_STEREO : I2S_SLOT_MODE_MONO;
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println();
  Serial.println("=== C3.4-debug INMP441 on PRIMARY I2S0 pins (17/18/19) ===");
  Serial.printf("Pins -> BCLK=%d WS=%d DIN=%d | 16 kHz 32-bit %s\n",
                PIN_I2S_BCLK, PIN_I2S_WS, PIN_I2S_DIN,
                modeSlot() == I2S_SLOT_MODE_STEREO ? "STEREO" : "MONO");

  i2s.setPins(PIN_I2S_BCLK, PIN_I2S_WS, -1, PIN_I2S_DIN);
  if (!i2s.begin(I2S_MODE_STD, 16000, I2S_DATA_BIT_WIDTH_32BIT, modeSlot(), I2S_STD_SLOT_LEFT)) {
    Serial.printf("ERROR: I2S begin() failed! lastError=%d\n", i2s.lastError());
    return;
  }
  i2sReady = true;
  Serial.println("I2S up on 17/18/19. Clap / speak to test. RAW hex + RMS/Peak every 200 ms.");
}

void loop() {
  if (!i2sReady) { Serial.println("ERROR: I2S not initialized."); delay(2000); return; }

  size_t bytesRead = i2s.readBytes(reinterpret_cast<char *>(rawBuf), sizeof(rawBuf));
  if (bytesRead == 0) {
    Serial.printf("ERROR: readBytes=0 lastError=%d\n", i2s.lastError());
    delay(500);
    return;
  }

  size_t n = bytesRead / sizeof(int32_t);

  Serial.print("RAW: ");
  for (size_t i = 0; i < 8 && i < n; i++) {
    Serial.printf("[%08lX] ", (unsigned long)rawBuf[i]);
  }

  double sumSq = 0.0;
  int32_t peak = 0;
  for (size_t i = 0; i < n; i++) {
    int32_t s = rawBuf[i] & 0x00FFFFFF;
    if (s & 0x00800000) s |= 0xFF000000;
    s >>= 6;
    int32_t a = s < 0 ? -s : s;
    if (a > peak) peak = a;
    sumSq += (double)s * (double)s;
  }
  double rms = sqrt(sumSq / (double)n);
  Serial.printf("| n=%u RMS=%.1f Peak=%ld\n", (unsigned)n, rms, (long)peak);

  delay(200);
}
