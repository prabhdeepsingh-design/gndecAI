/*
 * Stage 2.2 â€” ESP32-S3 GNDEC Voice Assistant Backend Integration
 *
 * Hardware:
 *   INMP441 Mic:  BCLK=GPIO4, WS=GPIO5, SD=GPIO6 (RX)
 *   MAX98357A Amp: BCLK=GPIO4, WS=GPIO5, DIN=GPIO7 (TX)
 *
 * Workflow:
 *   1. Record mic (16 kHz) -> PSRAM
 *   2. POST /api/transcribe -> text
 *   3. GET /api/ask?q={text} -> answer
 *   4. POST /api/tts{text} -> WAV bytes
 *   5. Parse WAV -> PSRAM
 *   6. I2S playback (24 kHz) -> speaker
 *   7. Return to RX
 *
 * Libraries: ESP_I2S, WiFi, HTTPClient, ArduinoJson
 * Core: Arduino ESP32 3.3.7
 */

#include <Arduino.h>
#include <ESP_I2S.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>

// ============================================================================
// Configuration (read from secrets.h)
// ============================================================================
#include "secrets.h"

// Pin definitions (preserved hardware wiring)
static const int PIN_BCLK     = 4;
static const int PIN_WS       = 5;
static const int PIN_DIN      = 6;
static const int PIN_DOUT     = 7;
static const int PIN_BOOT_BTN = 0;  // On-board BOOT button (active-LOW, safe post-boot)

// Audio parameters
static const uint32_t RX_RATE_HZ   = 16000;
static const uint32_t TX_RATE_HZ   = 24000;
static const uint32_t RECORD_SEC   = 3;
static const uint32_t RX_SAMPLES   = RX_RATE_HZ * RECORD_SEC; // 48,000
static const uint32_t RX_BYTES     = RX_SAMPLES * 2;          // 96,000
static const uint32_t REC_TIMEOUT_MS = 5000;

// WAV buffer (recorded PCM)
static uint8_t *wavBuffer = nullptr;
static size_t   wavSize   = 0;

// TTS audio buffer (received from backend)
static uint8_t *ttsBuffer = nullptr;
static size_t   ttsSize   = 0;

// I2S state
I2SClass i2s;
bool i2sActive = false;
bool txMode    = false;

// Language state ("auto" handles EN / Gurmukhi PA / Roman PA / mixed wirelessly)
String currentLang = "auto"; // "auto", "en", "pa", "pa-latn"

// Button debounce & Wi-Fi reconnect state
static const uint32_t BTN_DEBOUNCE_MS      = 50;
static const uint32_t WIFI_RETRY_COOLDOWN  = 5000;
bool     btnLastRaw                        = HIGH;
bool     btnStable                         = HIGH;
bool     btnPressedHandled                 = false;
uint32_t btnLastEdgeMs                     = 0;
uint32_t lastWifiAttemptMs                 = 0;

// ============================================================================
// WiFi & HTTP
// ============================================================================

// Each HTTP request uses a fresh local WiFiClient + HTTPClient with setReuse(false)
// to prevent stale keep-alive socket errors (-2 HTTPC_ERROR_SEND_HEADER_FAILED).

bool connectWiFi(uint32_t timeoutMs = 20000) {
  if (WiFi.status() == WL_CONNECTED) return true;
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.persistent(false);
  WiFi.disconnect(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.printf("Connecting to WiFi SSID: %s", WIFI_SSID);
  uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < timeoutMs) {
    delay(250);
    yield();
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("WiFi connected! IP=%s RSSI=%d dBm\n", WiFi.localIP().toString().c_str(), WiFi.RSSI());
    return true;
  }
  Serial.printf("ERROR: WiFi failed (status=%d)\n", WiFi.status());
  return false;
}

bool ensureWiFiConnected() {
  if (WiFi.status() == WL_CONNECTED) return true;
  Serial.println("WiFi disconnected; attempting reconnect...");
  return connectWiFi(15000);
}

bool checkBackendHealth() {
  if (!ensureWiFiConnected()) return false;
  WiFiClient client;
  HTTPClient http;
  http.setReuse(false);
  String url = String("http://") + BACKEND_HOST + ":" + String(BACKEND_PORT) + "/health";
  http.begin(client, url);
  http.setTimeout(8000);
  int code = http.GET();
  http.end();
  client.stop();
  Serial.printf("Backend /health (%s:%d) -> HTTP %d\n", BACKEND_HOST, BACKEND_PORT, code);
  return code == HTTP_CODE_OK;
}

String urlEncode(const String &str) {
  String encoded;
  char c;
  char buf[5];
  for (size_t i = 0; i < str.length(); i++) {
    c = str[i];
    if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
      encoded += c;
    } else if (c == ' ') {
      encoded += '+';
    } else {
      sprintf(buf, "%%%02X", (uint8_t)c);
      encoded += buf;
    }
  }
  return encoded;
}

// ============================================================================
// Audio Recording (INMP441 -> WAV)
// ============================================================================

bool initRX() {
  if (i2sActive) {
    if (!i2s.end()) { Serial.println("ERROR: i2s.end() failed"); return false; }
    i2sActive = false;
  }
  i2s.setPins(PIN_BCLK, PIN_WS, -1, PIN_DIN);
  if (!i2s.begin(I2S_MODE_STD, RX_RATE_HZ, I2S_DATA_BIT_WIDTH_32BIT,
                 I2S_SLOT_MODE_STEREO, I2S_STD_SLOT_BOTH)) {
    Serial.printf("ERROR: RX begin failed lastError=%d\n", i2s.lastError());
    i2sActive = false;
    return false;
  }
  i2sActive = true; txMode = false;
  Serial.println("I2S RX active (16 kHz, 32-bit stereo, mic on GPIO6)");
  return true;
}

void writeWavHeader(uint8_t *hdr, uint32_t pcmBytes) {
  uint32_t riffSize = 36 + pcmBytes;
  uint32_t byteRate = RX_RATE_HZ * 1 * 2;
  uint16_t blockAlign = 2;
  memcpy(hdr + 0, "RIFF", 4);
  memcpy(hdr + 4, &riffSize, 4);
  memcpy(hdr + 8, "WAVE", 4);
  memcpy(hdr + 12, "fmt ", 4);
  uint32_t subchunk1 = 16;
  uint16_t fmt = 1, ch = 1;
  memcpy(hdr + 16, &subchunk1, 4);
  memcpy(hdr + 20, &fmt, 2);
  memcpy(hdr + 22, &ch, 2);
  memcpy(hdr + 24, &RX_RATE_HZ, 4);
  memcpy(hdr + 28, &byteRate, 4);
  memcpy(hdr + 32, &blockAlign, 2);
  uint16_t bits = 16;
  memcpy(hdr + 34, &bits, 2);
  memcpy(hdr + 36, "data", 4);
  memcpy(hdr + 40, &pcmBytes, 4);
}

bool recordToWav() {
  if (!i2sActive || txMode) { Serial.println("ERROR: not in RX mode."); return false; }
  if (!wavBuffer) { Serial.println("ERROR: wavBuffer not allocated."); return false; }

  int32_t rawBuf[512];
  Serial.println("Warming up I2S DMA...");
  for (int f = 0; f < 16; f++) i2s.readBytes((char*)rawBuf, sizeof(rawBuf));

  uint32_t startMs = millis();
  uint32_t captured = 0;
  uint8_t *pcmOut = wavBuffer + 44;
  uint64_t sumSq = 0;
  int32_t peakAbs = 0;
  Serial.printf("Recording %u samples (%u sec)... Speak now!\n", RX_SAMPLES, RECORD_SEC);

  while (captured < RX_SAMPLES) {
    if (millis() - startMs > REC_TIMEOUT_MS) {
      Serial.printf("ERROR: timeout after %u samples\n", captured);
      return false;
    }
    uint32_t remaining = RX_SAMPLES - captured;
    uint32_t wantWords = min(512ul, remaining * 2);
    size_t got = i2s.readBytes((char*)rawBuf, wantWords * sizeof(int32_t));
    if (got == 0) {
      Serial.printf("ERROR: readBytes=0 lastError=%d\n", i2s.lastError());
      return false;
    }
    uint32_t words = got / sizeof(int32_t);
    for (uint32_t i = 0; i + 1 < words && captured < RX_SAMPLES; i += 2) {
      int32_t s = rawBuf[i] >> 15;
      s = constrain(s, -32768, 32767);
      int32_t absVal = (s < 0) ? -s : s;
      if (absVal > peakAbs) peakAbs = absVal;
      sumSq += (uint64_t)(s * s);
      pcmOut[captured * 2]     = (s >> 0) & 0xFF;
      pcmOut[captured * 2 + 1] = (s >> 8) & 0xFF;
      captured++;
    }
    yield();
  }
  uint32_t rms = (captured > 0) ? (uint32_t)sqrt((double)sumSq / (double)captured) : 0;
  writeWavHeader(wavBuffer, captured * 2);
  wavSize = 44 + captured * 2;
  Serial.printf("Recorded: %u samples (%u bytes WAV, RMS=%u, Peak=%ld)\n",
                captured, wavSize, rms, (long)peakAbs);
  return true;
}

// ============================================================================
// I2S Playback (WAV -> MAX98357A)
// ============================================================================

bool initTX() {
  if (txMode) { i2s.end(); i2sActive = false; txMode = false; }
  if (i2sActive && !txMode) {
    if (!i2s.end()) { Serial.println("ERROR: i2s.end() failed"); return false; }
    i2sActive = false;
  }
  i2s.setPins(PIN_BCLK, PIN_WS, PIN_DOUT, -1);
  if (!i2s.begin(I2S_MODE_STD, TX_RATE_HZ, I2S_DATA_BIT_WIDTH_16BIT,
                 I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
    Serial.printf("ERROR: TX begin failed lastError=%d\n", i2s.lastError());
    i2sActive = false; txMode = false;
    return false;
  }
  i2sActive = true; txMode = true;
  Serial.println("I2S TX active (24 kHz, 16-bit mono, amp on GPIO7)");
  return true;
}

static inline uint16_t readU16LE(const uint8_t *p) {
  uint16_t v = 0;
  memcpy(&v, p, sizeof(v));
  return v;
}

static inline uint32_t readU32LE(const uint8_t *p) {
  uint32_t v = 0;
  memcpy(&v, p, sizeof(v));
  return v;
}

bool playWav(uint8_t *wavData, size_t len) {
  if (!i2sActive || !txMode) { Serial.println("ERROR: not in TX mode."); return false; }
  if (!wavData || len < 44) { Serial.println("ERROR: null pointer or too short"); return false; }
  // Validate RIFF/WAVE header
  if (memcmp(wavData, "RIFF", 4) != 0 || memcmp(wavData + 8, "WAVE", 4) != 0) {
    Serial.println("ERROR: invalid WAV header");
    return false;
  }
  // Parse fmt chunk safely using memcpy helpers
  if (memcmp(wavData + 12, "fmt ", 4) != 0) {
    Serial.println("ERROR: no fmt chunk");
    return false;
  }
  uint32_t chunkSize = readU32LE(wavData + 16);
  if (chunkSize < 16 || 20 + chunkSize > len) {
    Serial.println("ERROR: fmt chunk invalid size");
    return false;
  }
  uint16_t audioFormat = readU16LE(wavData + 20);
  if (audioFormat != 1) { // PCM only
    Serial.printf("ERROR: unsupported audio format %u (only PCM=1 supported)\n", audioFormat);
    return false;
  }
  uint16_t numChannels   = readU16LE(wavData + 22);
  uint32_t sampleRate    = readU32LE(wavData + 24);
  uint16_t bitsPerSample = readU16LE(wavData + 34);
  if (sampleRate != 24000 || bitsPerSample != 16 || numChannels != 1) {
    Serial.printf("ERROR: unsupported format (rate=%u, bits=%u, ch=%u; need 24000, 16, 1)\n",
                  sampleRate, bitsPerSample, numChannels);
    return false;
  }
  // Locate data chunk by traversing chunks with bounds checks
  uint32_t dataOffset = 12 + 8 + chunkSize;
  if (dataOffset % 2 == 1) dataOffset++;

  bool foundData = false;
  uint32_t dataSize = 0;
  while (dataOffset + 8 <= len) {
    uint32_t cc = readU32LE(wavData + dataOffset);
    uint32_t sz = readU32LE(wavData + dataOffset + 4);
    if (cc == 0x61746164) { // "data" little-endian
      dataOffset += 8;
      dataSize = sz;
      foundData = true;
      break;
    }
    if (sz > len - (dataOffset + 8)) break;
    dataOffset += 8 + sz;
    if (dataOffset % 2 == 1) dataOffset++;
  }
  if (!foundData || dataOffset >= len) {
    Serial.println("ERROR: no data chunk found");
    return false;
  }
  size_t avail = len - dataOffset;
  size_t pcmLen = (dataSize > 0 && dataSize <= avail) ? dataSize : avail;
  if (pcmLen == 0) {
    Serial.println("ERROR: empty data chunk");
    return false;
  }
  size_t bytesWritten = i2s.write(wavData + dataOffset, pcmLen);
  Serial.printf("Played %u bytes (%u samples)\n", bytesWritten, bytesWritten / 2);
  return bytesWritten == pcmLen;
}

// ============================================================================
// Backend API Calls
// ============================================================================

String callTranscribe() {
  if (!ensureWiFiConnected()) {
    Serial.println("ERROR: WiFi not connected");
    return "";
  }
  const char *boundary = "----GNDECBoundary";
  String partLang = String("--") + boundary + "\r\n"
    "Content-Disposition: form-data; name=\"language\"\r\n\r\n" + currentLang + "\r\n";
  String partProv = String("--") + boundary + "\r\n"
    "Content-Disposition: form-data; name=\"provider\"\r\n\r\nauto\r\n";
  String partFileHdr = String("--") + boundary + "\r\n"
    "Content-Disposition: form-data; name=\"file\"; filename=\"esp32_rec.wav\"\r\n"
    "Content-Type: audio/wav\r\n\r\n";
  String closing = String("\r\n--") + boundary + "--\r\n";
  uint32_t contentLength = partLang.length() + partProv.length() + partFileHdr.length()
                         + wavSize + closing.length();

  WiFiClient client;
  client.setTimeout(45000);
  Serial.printf("Connecting to %s:%d/api/transcribe...\n", BACKEND_HOST, BACKEND_PORT);
  if (!client.connect(BACKEND_HOST, BACKEND_PORT)) {
    Serial.println("ERROR: TCP connect failed");
    return "";
  }
  client.printf("POST /api/transcribe HTTP/1.1\r\n");
  client.printf("Host: %s:%d\r\n", BACKEND_HOST, BACKEND_PORT);
  client.printf("X-API-KEY: %s\r\n", DEVICE_API_KEY);
  client.printf("Content-Type: multipart/form-data; boundary=%s\r\n", boundary);
  client.printf("Content-Length: %u\r\n", contentLength);
  client.print("Connection: close\r\n\r\n");
  client.print(partLang);
  client.print(partProv);
  client.print(partFileHdr);
  // Stream WAV data in chunks
  const size_t CHUNK = 4096;
  for (size_t sent = 0; sent < wavSize; sent += CHUNK) {
    size_t n = min(CHUNK, wavSize - sent);
    client.write(wavBuffer + sent, n);
  }
  client.print(closing);
  client.flush();

  // Read response
  uint32_t start = millis();
  while (client.connected() && !client.available()) {
    if (millis() - start > 45000) { Serial.println("ERROR: timeout"); client.stop(); return ""; }
    delay(20);
  }
  String statusLine = client.readStringUntil('\n');
  int httpCode = 0;
  int sp = statusLine.indexOf(' ');
  if (sp > 0) httpCode = statusLine.substring(sp + 1).toInt();
  // Skip headers
  while (client.available() || client.connected()) {
    String h = client.readStringUntil('\n');
    if (h == "\r" || h.length() == 0) break;
  }
  String body;
  uint32_t bodyStart = millis();
  while ((client.connected() || client.available()) && millis() - bodyStart < 5000) {
    while (client.available()) body += (char)client.read();
    delay(10);
  }
  client.stop();
  Serial.printf("HTTP %d\n", httpCode);
  if (httpCode != 200) {
    Serial.printf("Error: %s\n", body.c_str());
    return "";
  }
  // Parse JSON (ArduinoJson v7 dynamic document)
  JsonDocument doc;
  DeserializationError err = deserializeJson(doc, body);
  if (err) {
    Serial.printf("JSON parse error: %s\n", err.c_str());
    return "";
  }
  const char *text = doc["text"] | "";
  const char *detLang = doc["language"] | "";
  const char *prov = doc["provider"] | "";
  Serial.printf("Transcription (%s/%s): %s\n", prov, detLang, text);
  return String(text);
}

String callAsk(const String &question) {
  if (!ensureWiFiConnected()) {
    Serial.println("ERROR: WiFi not connected");
    return "";
  }
  WiFiClient client;
  HTTPClient http;
  http.setReuse(false);
  String url = String("http://") + BACKEND_HOST + ":" + String(BACKEND_PORT)
             + "/api/ask?phone=esp32&session_id=voice&q=" + urlEncode(question)
             + "&lang=" + currentLang;
  http.begin(client, url);
  http.setTimeout(120000);  // 120 seconds for RAG answer generation
  http.addHeader("X-API-KEY", DEVICE_API_KEY);
  int code = http.GET();
  String body = http.getString();
  http.end();
  client.stop();
  Serial.printf("/api/ask HTTP %d (%u bytes)\n", code, (unsigned int)body.length());
  if (code != HTTP_CODE_OK) {
    Serial.printf("ERROR: /api/ask failed (%d): %s\n", code, body.substring(0, 200).c_str());
    return "";
  }
  // Parse only required fields with ArduinoJson Filter to skip ~13 KB sources array safely
  JsonDocument filter;
  filter["answer"] = true;
  filter["detail"] = true;
  JsonDocument doc;
  DeserializationError err = deserializeJson(doc, body, DeserializationOption::Filter(filter));
  if (err) {
    Serial.printf("JSON parse error: %s\n", err.c_str());
    return "";
  }
  const char *answer = doc["answer"] | "";
  if (strlen(answer) == 0) {
    Serial.println("ERROR: empty answer in /api/ask response");
    return "";
  }
  Serial.printf("Answer (%u chars): %s\n", (unsigned int)strlen(answer), answer);
  return String(answer);
}

bool callTTS(const String &text) {
  if (!ensureWiFiConnected()) {
    Serial.println("ERROR: WiFi not connected");
    return false;
  }
  if (ttsBuffer) {
    free(ttsBuffer);
    ttsBuffer = nullptr;
    ttsSize = 0;
  }
  JsonDocument reqDoc;
  reqDoc["text"] = text;
  reqDoc["language"] = currentLang;
  String reqBody;
  if (serializeJson(reqDoc, reqBody) == 0) {
    Serial.println("ERROR: failed to serialize TTS JSON request");
    return false;
  }

  WiFiClient client;
  HTTPClient http;
  http.setReuse(false);
  http.begin(client, String("http://") + BACKEND_HOST + ":" + String(BACKEND_PORT) + "/api/tts");
  http.setTimeout(120000);  // 120 seconds for TTS generation
  http.addHeader("X-API-KEY", DEVICE_API_KEY);
  http.addHeader("Content-Type", "application/json");
  int code = http.POST(reqBody);
  if (code != HTTP_CODE_OK) {
    String errBody = http.getString();
    Serial.printf("ERROR: /api/tts returned %d: %s\n", code, errBody.substring(0, 200).c_str());
    http.end();
    return false;
  }
  int len = http.getSize();
  Serial.printf("TTS WAV size: %d bytes\n", len);
  if (len > 0 && len < 7 * 1024 * 1024) { // 5 MB max
    ttsBuffer = (uint8_t*)ps_malloc((size_t)len);
    if (!ttsBuffer) {
      Serial.println("ERROR: ps_malloc failed for TTS buffer");
      http.end();
      return false;
    }
    size_t received = 0;
    uint32_t startReadTime = millis();
    WiFiClient *stream = http.getStreamPtr();
    while ((http.connected() || stream->available()) && received < (size_t)len && (millis() - startReadTime) < 120000) {
      size_t avail = stream->available();
      if (avail > 0) {
        size_t toRead = min((size_t)4096, min(avail, (size_t)len - received));
        size_t n = stream->readBytes(ttsBuffer + received, toRead);
        received += n;
      } else {
        delay(5);
      }
      yield();
    }
    ttsSize = received;
    Serial.printf("Received %u bytes\n", (unsigned int)received);
    if (received != (size_t)len) {
      Serial.println("WARNING: incomplete TTS response");
      free(ttsBuffer); ttsBuffer = nullptr; ttsSize = 0;
      http.end();
      return false;
    }
  } else {
    Serial.println("ERROR: invalid TTS response size");
    http.end();
    return false;
  }
  http.end();
  return true;
}

// ============================================================================
// Serial Command Interface
// ============================================================================

void printHelp() {
  Serial.println("\nTriggers & Commands:");
  Serial.println("  BOOT button (GPIO 0) = Start voice conversation (press once)");
  Serial.println("  r = Diagnostic fallback trigger (record, transcribe, ask, TTS, playback)");
  Serial.println("  e = Set language to English");
  Serial.println("  p = Set language to Punjabi (Gurmukhi)");
  Serial.println("  l = Set language to Roman Punjabi (Latin)");
  Serial.println("  a = Set language to Auto-detect (default)");
  Serial.println("  h = Show this help");
  Serial.printf("Current language: %s | FreeHeap=%u FreePSRAM=%u\n",
                currentLang.c_str(), ESP.getFreeHeap(), ESP.getFreePsram());
}

String urlDecode(const String &src) {
  String out;
  out.reserve(src.length());
  for (size_t i = 0; i < src.length(); i++) {
    char c = src[i];
    if (c == '%' && i + 2 < src.length()) {
      auto hexVal = [](char ch) -> int {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
        if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
        return -1;
      };
      int hi = hexVal(src[i + 1]);
      int lo = hexVal(src[i + 2]);
      if (hi >= 0 && lo >= 0) {
        out += (char)((hi << 4) | lo);
        i += 2;
        continue;
      }
    } else if (c == '+') {
      out += ' ';
      continue;
    }
    out += c;
  }
  return out;
}

bool callVoiceAsk() {
  if (!ensureWiFiConnected()) return false;

  if (ttsBuffer) { free(ttsBuffer); ttsBuffer = nullptr; ttsSize = 0; }

  WiFiClient client;
  HTTPClient http;
  http.setReuse(false);
  http.setTimeout(60000);

  String url = String("http://") + BACKEND_HOST + ":" + String(BACKEND_PORT)
             + "/api/voice_ask?phone=esp32&session_id=voice&lang="
             + urlEncode(currentLang) + "&provider=auto";
  Serial.printf("Calling single-shot %s...\n", url.c_str());

  if (!http.begin(client, url)) {
    Serial.println("ERROR: voice_ask http.begin failed");
    return false;
  }
  const char *headerKeys[] = {"X-Transcript", "X-Answer"};
  http.collectHeaders(headerKeys, 2);
  http.addHeader("X-API-KEY", DEVICE_API_KEY);
  http.addHeader("Content-Type", "audio/wav");

  int code = http.POST(wavBuffer, wavSize);
  if (code != 200) {
    Serial.printf("voice_ask HTTP %d: %s\n", code, http.getString().c_str());
    http.end();
    return false;
  }

  String qText = urlDecode(http.header("X-Transcript"));
  String aText = urlDecode(http.header("X-Answer"));
  if (qText.length() > 0) {
    Serial.printf("Transcription (%s): %s\n", currentLang.c_str(), qText.c_str());
  }
  if (aText.length() > 0) {
    Serial.printf("Answer (%u chars): %s\n", (unsigned)aText.length(), aText.c_str());
  }

  int len = http.getSize();
  Serial.printf("voice_ask WAV size: %d bytes\n", len);
  if (len <= 0 || len > 7 * 1024 * 1024) {
    Serial.println("ERROR: invalid voice_ask response size");
    http.end();
    return false;
  }

  ttsBuffer = (uint8_t *)ps_malloc((size_t)len);
  if (!ttsBuffer) {
    Serial.println("ERROR: ps_malloc failed for voice_ask WAV");
    http.end();
    return false;
  }

  WiFiClient *stream = http.getStreamPtr();
  size_t received = 0;
  unsigned long startWait = millis();
  while (received < (size_t)len && (millis() - startWait) < 60000) {
    int avail = stream->available();
    if (avail > 0) {
      int toRead = min(avail, (int)min((size_t)4096, (size_t)len - received));
      int n = stream->readBytes(ttsBuffer + received, toRead);
      if (n > 0) received += (size_t)n;
    } else if (!http.connected()) {
      break;
    } else {
      delay(2);
    }
  }
  http.end();

  ttsSize = received;
  Serial.printf("Received %u bytes\n", (unsigned)ttsSize);
  if (ttsSize < 44) {
    free(ttsBuffer); ttsBuffer = nullptr; ttsSize = 0;
    return false;
  }
  return true;
}

void runVoiceWorkflow() {
  Serial.println("Starting full voice workflow...");
  if (!recordToWav()) {
    Serial.println("Recording failed");
    return;
  }
  if (!callVoiceAsk()) {
    Serial.println("voice_ask failed; falling back to 3-step HTTP workflow...");
    String text = callTranscribe();
    if (text.length() == 0) {
      Serial.println("Transcription empty or failed");
      return;
    }
    String answer = callAsk(text);
    if (answer.length() == 0) {
      Serial.println("Ask failed");
      return;
    }
    if (!callTTS(answer)) {
      Serial.println("TTS failed");
      return;
    }
  }
  if (!initTX()) {
    Serial.println("TX init failed");
    free(ttsBuffer); ttsBuffer = nullptr; ttsSize = 0;
    initRX();
    return;
  }
  if (!playWav(ttsBuffer, ttsSize)) {
    Serial.println("Playback failed");
  }
  free(ttsBuffer); ttsBuffer = nullptr; ttsSize = 0;
  if (!initRX()) {
    Serial.println("RX restore failed");
    return;
  }
  Serial.printf("Workflow complete. Ready. (FreeHeap=%u FreePSRAM=%u)\n",
                ESP.getFreeHeap(), ESP.getFreePsram());
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n=== Stage 2.2 GNDEC Voice Assistant (Method 2: Single-Request /api/voice_ask) ===");

  pinMode(PIN_BOOT_BTN, INPUT_PULLUP);
  btnLastRaw = digitalRead(PIN_BOOT_BTN);
  btnStable = btnLastRaw;

  // Runtime validation for empty credentials
  if (strlen(WIFI_SSID) == 0 || strlen(WIFI_PASSWORD) == 0 || strlen(DEVICE_API_KEY) == 0) {
    Serial.println("ERROR: secrets.h contains empty credentials. Edit and recompile.");
    while (1) { delay(1000); } // Halt
  }

  // Allocate PSRAM for recording (3s @ 16kHz 16-bit)
  wavBuffer = (uint8_t*)ps_malloc(RX_BYTES + 44);
  if (!wavBuffer) {
    Serial.println("ERROR: ps_malloc failed for recording buffer");
    return;
  }
  Serial.printf("Recording buffer: %u bytes | FreeHeap=%u FreePSRAM=%u\n",
                RX_BYTES + 44, ESP.getFreeHeap(), ESP.getFreePsram());
  if (!initRX()) return;
  connectWiFi();
  checkBackendHealth();
  printHelp();
}

void loop() {
  if (!i2sActive) { delay(500); return; }

  // Non-blocking Wi-Fi reconnect guard when disconnected
  if (WiFi.status() != WL_CONNECTED && (millis() - lastWifiAttemptMs >= WIFI_RETRY_COOLDOWN)) {
    lastWifiAttemptMs = millis();
    connectWiFi(10000);
  }

  // Physical BOOT button (GPIO 0) with 50 ms debounce; fires once per press
  bool rawBtn = digitalRead(PIN_BOOT_BTN);
  if (rawBtn != btnLastRaw) {
    btnLastEdgeMs = millis();
    btnLastRaw = rawBtn;
  }
  if ((millis() - btnLastEdgeMs) >= BTN_DEBOUNCE_MS && rawBtn != btnStable) {
    btnStable = rawBtn;
    if (btnStable == HIGH) {
      btnPressedHandled = false;
    }
  }
  if (btnStable == LOW && !btnPressedHandled) {
    btnPressedHandled = true;
    runVoiceWorkflow();
  }

  // Diagnostic Serial fallback commands
  if (!Serial.available()) {
    delay(10);
    return;
  }
  char c = Serial.read();
  while (Serial.available()) Serial.read();

  switch (c) {
    case 'r': case 'R':
      runVoiceWorkflow();
      break;
    case 'e': case 'E':
      currentLang = "en";
      Serial.printf("Language set to: %s\n", currentLang.c_str());
      break;
    case 'p': case 'P':
      currentLang = "pa";
      Serial.printf("Language set to: %s\n", currentLang.c_str());
      break;
    case 'l': case 'L':
      currentLang = "pa-latn";
      Serial.printf("Language set to: %s\n", currentLang.c_str());
      break;
    case 'a': case 'A':
      currentLang = "auto";
      Serial.printf("Language set to: %s\n", currentLang.c_str());
      break;
    case 'h': case 'H':
      printHelp();
      break;
  }
}