/*
 * Stage C3.5.1 — ESP32-S3 MAX98357A Speaker Diagnostic
 *
 * Wiring:
 *   MAX98357A BCLK -> GPIO 4
 *   MAX98357A LRC  -> GPIO 5
 *   MAX98357A DIN  -> GPIO 7
 *   MAX98357A VIN  -> 3.3V
 *   MAX98357A GND  -> GND
 *   MAX98357A SD   -> 3.3V
 *   MAX98357A GAIN -> GND
 *   Speaker +      -> MAX98357A OUT+
 *   Speaker -      -> MAX98357A OUT-
 *
 * Core: Arduino ESP32 3.3.7 (uses <ESP_I2S.h>)
 * No backend, no APIs, no recording.
 */

#include <Arduino.h>
#include <ESP_I2S.h>
#include <math.h>

static const int PIN_I2S_BCLK = 4;
static const int PIN_I2S_WS   = 5;
static const int PIN_I2S_DOUT = 7;

static const uint32_t SAMPLE_RATE_HZ = 24000;
static const uint32_t TONE_FREQ_HZ   = 440;
static const uint32_t DURATION_MS    = 1000;
static const uint32_t NUM_SAMPLES    = (SAMPLE_RATE_HZ * DURATION_MS) / 1000;

I2SClass i2s;
int16_t toneBuffer[NUM_SAMPLES];
bool i2sReady = false;

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println();
  Serial.println("=== Stage C3.5.1 — MAX98357A Speaker Diagnostic ===");
  Serial.printf("Pins -> BCLK=%d WS=%d DOUT=%d\n", PIN_I2S_BCLK, PIN_I2S_WS, PIN_I2S_DOUT);

  // Generate 440 Hz sine wave (16-bit, mono)
  const float amplitude = 0.3f * 32767.0f; // Conservative volume
  for (uint32_t i = 0; i < NUM_SAMPLES; i++) {
    float t = (float)i / SAMPLE_RATE_HZ;
    toneBuffer[i] = (int16_t)(amplitude * sinf(2.0f * PI * TONE_FREQ_HZ * t));
  }
  Serial.printf("Generated %u samples of 440 Hz tone (amplitude=%.1f)\n", NUM_SAMPLES, amplitude);

  i2s.setPins(PIN_I2S_BCLK, PIN_I2S_WS, PIN_I2S_DOUT);
  if (!i2s.begin(I2S_MODE_STD, SAMPLE_RATE_HZ, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
    Serial.printf("ERROR: I2S begin() failed! lastError=%d\n", i2s.lastError());
    return;
  }
  i2sReady = true;
  Serial.println("I2S initialized at 24000 Hz, 16-bit, Mono Left.");
  Serial.println("Type 't' + Enter to play the tone once.");
  Serial.println("NOTE: Disconnect INMP441 before testing playback.");
}

void loop() {
  if (!i2sReady) {
    Serial.println("ERROR: I2S not initialized. Check wiring and reset board.");
    delay(2000);
    return;
  }

  if (Serial.available()) {
    char c = static_cast<char>(Serial.read());
    if (c == 't' || c == 'T') {
      while (Serial.available()) Serial.read(); // drain newline
      Serial.println("Playing 440 Hz tone...");
      size_t bytesWritten = i2s.write((const uint8_t*)toneBuffer, sizeof(toneBuffer));
      Serial.printf("Played %u bytes (%u samples).\n", bytesWritten, bytesWritten / sizeof(int16_t));
      Serial.println("Tone complete. Type 't' to play again.");
    }
  }
  delay(50);
}
