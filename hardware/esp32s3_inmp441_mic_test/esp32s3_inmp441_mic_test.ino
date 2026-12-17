/*
 * Stage C3.3 — Standalone ESP32-S3-N16R8 + INMP441 Microphone Diagnostic
 *
 * Wiring:
 *   INMP441 VDD -> ESP32-S3 3V3
 *   INMP441 GND -> ESP32-S3 GND
 *   INMP441 L/R -> GND (Left channel)
 *   INMP441 SCK -> GPIO 4 (BCLK)
 *   INMP441 WS  -> GPIO 5 (LRCLK)
 *   INMP441 SD  -> GPIO 6 (DIN)
 *
 * Core: Arduino ESP32 3.3.7 (uses <ESP_I2S.h>)
 * No Wi-Fi, no cloud APIs, no recording saved.
 */

#include <Arduino.h>
#include <ESP_I2S.h>
#include <math.h>

static const int PIN_I2S_BCLK = 4;  // INMP441 SCK
static const int PIN_I2S_WS   = 5;  // INMP441 WS
static const int PIN_I2S_DIN  = 6;  // INMP441 SD

static const uint32_t SAMPLE_RATE_HZ = 16000;
static const size_t   READ_SAMPLES   = 512;  // 32 ms window at 16 kHz

I2SClass i2s;
int32_t rawBuf[READ_SAMPLES];
bool i2sReady = false;

void setup() {
  Serial.begin(115200);
  delay(1500);

  Serial.println();
  Serial.println("=== GNDEC Assistant — Stage C3.3 INMP441 Mic Diagnostic ===");
  Serial.printf("Chip: %s | Flash: %u MB | PSRAM: %s (%u bytes)\n",
                ESP.getChipModel(),
                ESP.getFlashChipSize() / (1024 * 1024),
                psramFound() ? "FOUND" : "NOT FOUND",
                ESP.getPsramSize());
  Serial.printf("I2S Pins -> BCLK(SCK): GPIO %d, WS: GPIO %d, DIN(SD): GPIO %d\n",
                PIN_I2S_BCLK, PIN_I2S_WS, PIN_I2S_DIN);

  i2s.setPins(PIN_I2S_BCLK, PIN_I2S_WS, -1, PIN_I2S_DIN);
  if (!i2s.begin(I2S_MODE_STD, SAMPLE_RATE_HZ, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
    Serial.printf("ERROR: I2S begin() failed! lastError=%d\n", i2s.lastError());
    return;
  }

  i2sReady = true;
  Serial.println("I2S initialized at 16000 Hz, 32-bit slot, Mono Left.");
  Serial.println("Speak or clap near the INMP441 to verify non-zero RMS/Peak readings...");
}

void loop() {
  if (!i2sReady) {
    Serial.println("ERROR: I2S not initialized. Check wiring and reset board.");
    delay(2000);
    return;
  }

  size_t bytesToRead = sizeof(rawBuf);
  size_t bytesRead = i2s.readBytes(reinterpret_cast<char *>(rawBuf), bytesToRead);
  if (bytesRead == 0) {
    Serial.printf("ERROR: I2S readBytes returned 0 (lastError=%d)\n", i2s.lastError());
    delay(500);
    return;
  }

  size_t samplesRead = bytesRead / sizeof(int32_t);
  double sumSq = 0.0;
  int32_t peak = 0;

  for (size_t i = 0; i < samplesRead; i++) {
    // INMP441 outputs 24-bit signed audio MSB-aligned in 32-bit I2S frame.
    // Shift down by 14 bits to scale cleanly into ~18-bit signed range.
    int32_t sample = rawBuf[i] >> 14;
    int32_t absVal = sample < 0 ? -sample : sample;
    if (absVal > peak) {
      peak = absVal;
    }
    sumSq += static_cast<double>(sample) * static_cast<double>(sample);
  }

  double rms = sqrt(sumSq / static_cast<double>(samplesRead));
  Serial.printf("samples=%u | RMS=%.1f | Peak=%ld\n",
                static_cast<unsigned>(samplesRead),
                rms,
                static_cast<long>(peak));

  delay(200);
}
