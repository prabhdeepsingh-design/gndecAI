/*
 * Stage C3.4-debug — INMP441 I2S mode-isolation diagnostic (READ-ONLY, no Wi-Fi/API)
 *
 * Purpose: The original C3.3 sketch (32-bit slot, MONO LEFT, 16 kHz) now reads
 *          RMS=0 / Peak=0. This variant sweeps I2S data-width / slot mode so we
 *          can see whether the INMP441 is driving SD at all, by printing RAW hex
 *          words as well as RMS/Peak.
 *
 * Wiring (unchanged):
 *   VDD -> 3V3 | GND -> GND | L/R -> GND (Left)
 *   SCK -> GPIO 4 | WS -> GPIO 5 | SD -> GPIO 6
 *
 * Core: Arduino ESP32 3.3.7 (<ESP_I2S.h>)
 */

#include <Arduino.h>
#include <ESP_I2S.h>
#include <math.h>

static const int PIN_I2S_BCLK = 4;
static const int PIN_I2S_WS   = 5;
static const int PIN_I2S_DIN  = 6;

static const size_t READ_SAMPLES = 512;   // int32 slots per read

I2SClass i2s;
int32_t rawBuf[READ_SAMPLES];
bool i2sReady = false;

// --- mode selector: change and re-upload to sweep ---------------------------
// 0 = 16 kHz, 32-bit, MONO LEFT   (original C3.3 config)
// 1 = 16 kHz, 32-bit, STEREO BOTH
// 2 = 16 kHz, 24-bit, STEREO BOTH
// 3 = 24 kHz, 24-bit, STEREO BOTH
// 4 = 16 kHz, 16-bit, MONO LEFT
static const int MODE = 1;
// ---------------------------------------------------------------------------

static uint32_t modeRate() {
  switch (MODE) {
    case 3: return 24000;
    default: return 16000;
  }
}
static i2s_data_bit_width_t modeWidth() {
  switch (MODE) {
    case 2: case 3: return I2S_DATA_BIT_WIDTH_24BIT;
    case 4:         return I2S_DATA_BIT_WIDTH_16BIT;
    default:        return I2S_DATA_BIT_WIDTH_32BIT;
  }
}
static i2s_slot_mode_t modeSlot() {
  switch (MODE) {
    case 1: case 2: case 3: return I2S_SLOT_MODE_STEREO;
    default:                return I2S_SLOT_MODE_MONO;
  }
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println();
  Serial.println("=== C3.4-debug INMP441 I2S mode-isolation diagnostic ===");
  Serial.printf("MODE=%d | Rate=%u | Width=%d-bit | Slot=%s\n",
                MODE, modeRate(),
                (modeWidth() == I2S_DATA_BIT_WIDTH_32BIT ? 32 :
                 modeWidth() == I2S_DATA_BIT_WIDTH_24BIT ? 24 : 16),
                modeSlot() == I2S_SLOT_MODE_STEREO ? "STEREO" : "MONO");
  Serial.printf("Pins -> BCLK=%d WS=%d DIN=%d\n", PIN_I2S_BCLK, PIN_I2S_WS, PIN_I2S_DIN);

  i2s.setPins(PIN_I2S_BCLK, PIN_I2S_WS, -1, PIN_I2S_DIN);
  if (!i2s.begin(I2S_MODE_STD, modeRate(), modeWidth(), modeSlot(), I2S_STD_SLOT_LEFT)) {
    Serial.printf("ERROR: I2S begin() failed! lastError=%d\n", i2s.lastError());
    return;
  }
  i2sReady = true;
  Serial.println("I2S up. Printing RAW hex + RMS/Peak every 200 ms. Clap / speak to test.");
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

  // Raw hex of first 8 slots — this is the decisive evidence.
  Serial.print("RAW: ");
  for (size_t i = 0; i < 8 && i < n; i++) {
    Serial.printf("[%08lX] ", (unsigned long)rawBuf[i]);
  }

  // RMS/Peak over signed 24-bit content (mask + sign-extend) so every width works.
  double sumSq = 0.0;
  int32_t peak = 0;
  for (size_t i = 0; i < n; i++) {
    int32_t s = rawBuf[i] & 0x00FFFFFF;
    if (s & 0x00800000) s |= 0xFF000000;   // sign-extend 24-bit
    s >>= 6;                                // scale into ~17-bit range
    int32_t a = s < 0 ? -s : s;
    if (a > peak) peak = a;
    sumSq += (double)s * (double)s;
  }
  double rms = sqrt(sumSq / (double)n);
  Serial.printf("| n=%u RMS=%.1f Peak=%ld\n", (unsigned)n, rms, (long)peak);

  delay(200);
}
