/*
 * Stage 1.1 — ESP32-S3 Integrated Microphone + Speaker (corrected)
 *
 * INMP441 Mic: BCLK=GPIO4, WS=GPIO5, SD=GPIO6 (RX)
 * MAX98357A Amp: BCLK=GPIO4, WS=GPIO5, DIN=GPIO7 (TX)
 *
 * Sequential I2S: RX -> capture -> TX -> play -> RX (verified end() between switches)
 * Core: Arduino ESP32 3.3.7 (<ESP_I2S.h>)
 */

#include <Arduino.h>
#include <ESP_I2S.h>
#include <math.h>

// Pin definitions
static const int PIN_BCLK = 4;
static const int PIN_WS   = 5;
static const int PIN_DIN  = 6;  // Mic SD
static const int PIN_DOUT = 7;  // Amp DIN

// Parameters
static const uint32_t RX_RATE_HZ   = 16000;
static const uint32_t TX_RATE_HZ   = 24000;
static const uint32_t REC_DURATION_S = 1;
static const uint32_t REC_SAMPLES  = RX_RATE_HZ * REC_DURATION_S; // 16,000
static const uint32_t REC_TIMEOUT_MS = 3000;

I2SClass i2s;
int16_t *recBuffer = nullptr;     // PSRAM, REC_SAMPLES * 2 bytes
bool i2sActive = false;
bool txMode    = false;

enum Cmd { CMD_NONE, CMD_R, CMD_T, CMD_C, CMD_H };

// ---------------------------------------------------------------------------
// I2S helpers
// ---------------------------------------------------------------------------

bool initRX() {
  if (i2sActive) { i2s.end(); i2sActive = false; }
  i2s.setPins(PIN_BCLK, PIN_WS, -1, PIN_DIN);      // dout=-1, din=GPIO6
  if (!i2s.begin(I2S_MODE_STD, RX_RATE_HZ, I2S_DATA_BIT_WIDTH_32BIT,
                 I2S_SLOT_MODE_STEREO, I2S_STD_SLOT_BOTH)) {
    Serial.printf("ERROR: RX begin failed lastError=%d\n", i2s.lastError());
    return false;
  }
  i2sActive = true; txMode = false;
  Serial.println("I2S RX active (16 kHz, 32-bit stereo, mic on GPIO6)");
  return true;
}

bool initTX() {
  if (i2sActive) { i2s.end(); i2sActive = false; }
  i2s.setPins(PIN_BCLK, PIN_WS, PIN_DOUT, -1);     // dout=GPIO7, din=-1
  if (!i2s.begin(I2S_MODE_STD, TX_RATE_HZ, I2S_DATA_BIT_WIDTH_16BIT,
                 I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
    Serial.printf("ERROR: TX begin failed lastError=%d\n", i2s.lastError());
    return false;
  }
  i2sActive = true; txMode = true;
  Serial.println("I2S TX active (24 kHz, 16-bit mono, amp on GPIO7)");
  return true;
}

// ---------------------------------------------------------------------------
// Recording: INMP441 left-channel, 32-bit stereo frames -> 16-bit mono PCM
// ---------------------------------------------------------------------------

bool recordToPSRAM() {
  if (!i2sActive || txMode) { Serial.println("ERROR: not in RX mode."); return false; }
  if (!recBuffer) { Serial.println("ERROR: no buffer."); return false; }

  int32_t rawBuf[512];
  Serial.println("Warming up I2S DMA...");
  for (int f = 0; f < 16; f++) {
    i2s.readBytes((char*)rawBuf, sizeof(rawBuf));
  }

  uint32_t startMs = millis();
  uint32_t captured = 0;
  int16_t *out = recBuffer;
  Serial.printf("Recording %u samples... Speak now!\n", REC_SAMPLES);

  while (captured < REC_SAMPLES) {
    if (millis() - startMs > REC_TIMEOUT_MS) {
      Serial.printf("ERROR: timeout after %u samples\n", captured);
      return false;
    }
    uint32_t remaining = REC_SAMPLES - captured;
    uint32_t wantWords = min(512ul, remaining * 2);
    size_t got = i2s.readBytes((char*)rawBuf, wantWords * sizeof(int32_t));
    if (got == 0) {
      Serial.printf("ERROR: readBytes=0 lastError=%d\n", i2s.lastError());
      return false;
    }
    uint32_t words = got / sizeof(int32_t);
    for (uint32_t i = 0; i + 1 < words && captured < REC_SAMPLES; i += 2) {
      int32_t s = rawBuf[i] >> 15;             // left channel -> 16-bit
      s = constrain(s, -32768, 32767);
      *out++ = (int16_t)s;
      captured++;
    }
  }
  Serial.printf("Captured: %u samples (%u bytes)\n", captured, captured * 2);
  return true;
}

// ---------------------------------------------------------------------------
// Playback: 440 Hz tone at TX rate, low volume
// ---------------------------------------------------------------------------

bool playTone() {
  if (!i2sActive || !txMode) { Serial.println("ERROR: not in TX mode."); return false; }

  static int16_t toneBuf[24000]; // 1 s @ 24 kHz
  const float amp = 0.15f * 32767.0f;
  for (uint32_t i = 0; i < 24000; i++) {
    float t = (float)i / TX_RATE_HZ;
    toneBuf[i] = (int16_t)(amp * sinf(2.0f * PI * 440.0f * t));
  }
  size_t written = i2s.write((const uint8_t*)toneBuf, sizeof(toneBuf));
  Serial.printf("Played %u bytes (%u samples)\n", written, written / 2);
  return true;
}

// ---------------------------------------------------------------------------
// Full cycle: RX -> record -> TX -> play -> RX
// ---------------------------------------------------------------------------

bool fullCycle() {
  if (!initRX()) return false;
  if (!recordToPSRAM()) { i2s.end(); i2sActive = false; return false; }
  if (!initTX()) { i2s.end(); i2sActive = false; return false; }
  if (!playTone()) { i2s.end(); i2sActive = false; return false; }
  if (!initRX()) { Serial.println("ERROR: failed to restore RX"); return false; }
  Serial.println("Cycle complete. Ready.");
  return true;
}

// ---------------------------------------------------------------------------
// Serial interface
// ---------------------------------------------------------------------------

void printHelp() {
  Serial.println("Commands:");
  Serial.println("  r = Record mic, switch to TX, play test tone, return to RX");
  Serial.println("  t = Switch to TX, play test tone, return to RX");
  Serial.println("  c = Full cycle: RX -> record -> TX -> play -> RX");
  Serial.println("  h = Show this help");
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n=== Stage 1.1 Integrated Audio ===");
  recBuffer = (int16_t*)ps_malloc(REC_SAMPLES * 2);
  if (!recBuffer) { Serial.println("ERROR: ps_malloc failed"); return; }
  Serial.printf("PSRAM buffer: %u bytes\n", REC_SAMPLES * 2);
  if (!initRX()) return;
  printHelp();
}

void loop() {
  if (!i2sActive) { delay(500); return; }
  if (!Serial.available()) return;
  char c = Serial.read();
  while (Serial.available()) Serial.read(); // drain newline
  switch (c) {
    case 'r': case 'R':
      if (!txMode) { recordToPSRAM(); initTX(); playTone(); initRX(); }
      else { Serial.println("ERROR: already in TX mode. Use 'c' for full cycle."); }
      break;
    case 't': case 'T':
      initTX(); playTone(); initRX();
      break;
    case 'c': case 'C':
      fullCycle();
      break;
    case 'h': case 'H':
      printHelp();
      break;
  }
}