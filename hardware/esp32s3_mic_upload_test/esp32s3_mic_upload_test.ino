/*
 * Stage C3.4 — Standalone ESP32-S3-N16R8 INMP441 WAV Record + /api/transcribe Upload Test
 *
 * Wiring:
 *   INMP441 VDD -> 3V3 | GND -> GND | L/R -> GND
 *   INMP441 SCK -> GPIO 4 | WS -> GPIO 5 | SD -> GPIO 6
 *
 * Manual Trigger: Type 'r' and press Enter in Serial Monitor (115200 baud)
 * to record 4 seconds (16 kHz, 16-bit mono PCM WAV in PSRAM) and upload once.
 * Never auto-retries or exposes API keys.
 */

#include <Arduino.h>
#include <ESP_I2S.h>
#include <WiFi.h>
#include <math.h>

#if __has_include("secrets.h")
  #include "secrets.h"
  #define HAS_LOCAL_SECRETS 1
#else
  #define HAS_LOCAL_SECRETS 0
  #define WIFI_SSID       ""
  #define WIFI_PASSWORD   ""
  #define BACKEND_HOST    "192.168.1.12"
  #define BACKEND_PORT    8000
  #define DEVICE_API_KEY  ""
#endif

static const int PIN_I2S_BCLK = 4;
static const int PIN_I2S_WS   = 5;
static const int PIN_I2S_DIN  = 6;

static const uint32_t SAMPLE_RATE_HZ   = 16000;
static const uint16_t NUM_CHANNELS     = 1;
static const uint16_t BITS_PER_SAMPLE  = 16;
static const uint32_t RECORD_SECONDS   = 4;
static const uint32_t TOTAL_SAMPLES    = SAMPLE_RATE_HZ * RECORD_SECONDS;
static const uint32_t PCM_DATA_BYTES   = TOTAL_SAMPLES * (BITS_PER_SAMPLE / 8) * NUM_CHANNELS;
static const uint32_t WAV_HEADER_BYTES = 44;
static const uint32_t TOTAL_WAV_BYTES  = WAV_HEADER_BYTES + PCM_DATA_BYTES;

static const uint32_t WIFI_TIMEOUT_MS  = 20000;
static const uint32_t HTTP_TIMEOUT_MS  = 45000;
static const size_t   I2S_CHUNK_SAMPS  = 512;

I2SClass i2s;
uint8_t *wavBuffer = nullptr;
int32_t  i2sRaw[I2S_CHUNK_SAMPS];
bool     i2sReady = false;

// Runtime language selection for /api/transcribe (e / p / a).
String   currentLang   = "auto";   // "en", "pa", or "auto"
String   currentLangLabel = "Automatic (auto)";

void writeWavHeader(uint8_t *hdr, uint32_t pcmBytes) {
  uint32_t riffSize = 36 + pcmBytes;
  uint32_t byteRate = SAMPLE_RATE_HZ * NUM_CHANNELS * (BITS_PER_SAMPLE / 8);
  uint16_t blockAlign = NUM_CHANNELS * (BITS_PER_SAMPLE / 8);

  memcpy(hdr + 0, "RIFF", 4);
  memcpy(hdr + 4, &riffSize, 4);
  memcpy(hdr + 8, "WAVE", 4);
  memcpy(hdr + 12, "fmt ", 4);
  uint32_t subchunk1Size = 16;
  uint16_t audioFormat = 1; // PCM
  memcpy(hdr + 16, &subchunk1Size, 4);
  memcpy(hdr + 20, &audioFormat, 2);
  memcpy(hdr + 22, &NUM_CHANNELS, 2);
  memcpy(hdr + 24, &SAMPLE_RATE_HZ, 4);
  memcpy(hdr + 28, &byteRate, 4);
  memcpy(hdr + 32, &blockAlign, 2);
  memcpy(hdr + 34, &BITS_PER_SAMPLE, 2);
  memcpy(hdr + 36, "data", 4);
  memcpy(hdr + 40, &pcmBytes, 4);
}

bool ensureWiFi() {
  if (WiFi.status() == WL_CONNECTED) return true;
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.printf("Connecting to Wi-Fi SSID: %s", WIFI_SSID);
  uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - start) < WIFI_TIMEOUT_MS) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("Wi-Fi connected! IP=%s RSSI=%d dBm\n", WiFi.localIP().toString().c_str(), WiFi.RSSI());
    return true;
  }
  Serial.printf("ERROR: Wi-Fi failed (status=%d)\n", static_cast<int>(WiFi.status()));
  return false;
}

bool recordFourSeconds() {
  if (!i2sReady || !wavBuffer) return false;

  Serial.println("Warming up I2S DMA...");
  for (int f = 0; f < 16; f++) {
    i2s.readBytes(reinterpret_cast<char *>(i2sRaw), sizeof(i2sRaw));
  }

  Serial.println("Recording 4 seconds of 16 kHz mono 16-bit PCM audio... Speak now!");
  uint32_t recStart = millis();
  int16_t *pcmOut = reinterpret_cast<int16_t *>(wavBuffer + WAV_HEADER_BYTES);
  size_t samplesCollected = 0;
  double sumRaw = 0.0;
  double sumSq = 0.0;
  int32_t peak = 0;
  size_t clipped = 0;

  float prevX = 0.0f;
  float prevY = 0.0f;
  bool printedHex = false;

  while (samplesCollected < TOTAL_SAMPLES) {
    size_t framesWant = min(I2S_CHUNK_SAMPS / 2, static_cast<size_t>(TOTAL_SAMPLES - samplesCollected));
    size_t bytesRead = i2s.readBytes(reinterpret_cast<char *>(i2sRaw), framesWant * 2 * sizeof(int32_t));
    if (bytesRead == 0) {
      Serial.printf("ERROR: I2S readBytes returned 0 (lastError=%d)\n", i2s.lastError());
      return false;
    }
    size_t gotWords = bytesRead / sizeof(int32_t);
    if (!printedHex && gotWords >= 16) {
      printedHex = true;
      Serial.print("RAW_HEX_LR: ");
      for (int k = 0; k < 16; k += 2) {
        Serial.printf("[L=%08lX R=%08lX] ", static_cast<unsigned long>(i2sRaw[k]), static_cast<unsigned long>(i2sRaw[k + 1]));
      }
      Serial.println();
    }
    for (size_t i = 0; i + 1 < gotWords && samplesCollected < TOTAL_SAMPLES; i += 2) {
      // Left channel (L/R -> GND) in 64-BCLK stereo frame
      float x = static_cast<float>(i2sRaw[i] >> 15);
      sumRaw += x;
      // 1st-order DC-removal high-pass filter
      float y = x - prevX + 0.995f * prevY;
      prevX = x;
      prevY = y;

      int32_t s = static_cast<int32_t>(y);
      if (s >= 32767) { s = 32767; clipped++; }
      else if (s <= -32768) { s = -32768; clipped++; }
      int16_t s16 = static_cast<int16_t>(s);
      pcmOut[samplesCollected++] = s16;

      int32_t absV = s < 0 ? -s : s;
      if (absV > peak) peak = absV;
      sumSq += static_cast<double>(s16) * static_cast<double>(s16);
    }
  }

  uint32_t recMs = millis() - recStart;
  writeWavHeader(wavBuffer, PCM_DATA_BYTES);
  double dcMean = sumRaw / static_cast<double>(samplesCollected);
  double acRms = sqrt(sumSq / static_cast<double>(samplesCollected));
  Serial.printf("Recording complete: %u bytes in %u ms | DC_Mean=%.1f | AC_RMS=%.1f | Peak=%ld | Clipped=%u\n",
                static_cast<unsigned>(TOTAL_WAV_BYTES), static_cast<unsigned>(recMs),
                dcMean, acRms, static_cast<long>(peak), static_cast<unsigned>(clipped));
  return true;
}

String extractJsonField(const String &json, const char *key) {
  String pat = String("\"") + key + "\":";
  int idx = json.indexOf(pat);
  if (idx < 0) return "";
  idx += pat.length();
  while (idx < static_cast<int>(json.length()) && (json[idx] == ' ' || json[idx] == '\t')) idx++;
  if (idx >= static_cast<int>(json.length()) || json[idx] != '"') return "";
  idx++;
  String out;
  bool esc = false;
  for (; idx < static_cast<int>(json.length()); idx++) {
    char c = json[idx];
    if (esc) {
      if (c == 'n') out += '\n';
      else out += c;
      esc = false;
    } else if (c == '\\') {
      esc = true;
    } else if (c == '"') {
      break;
    } else {
      out += c;
    }
  }
  return out;
}

void uploadToTranscribe() {
  if (!ensureWiFi()) return;
  if (strlen(DEVICE_API_KEY) == 0) {
    Serial.println("ERROR: DEVICE_API_KEY is empty in secrets.h.");
    return;
  }

  const char *boundary = "----GNDECESP32S3Boundary";
  String partLang = String("--") + boundary + "\r\n"
    "Content-Disposition: form-data; name=\"language\"\r\n\r\n"
    + currentLang + "\r\n";
  String partProv = String("--") + boundary + "\r\n"
    "Content-Disposition: form-data; name=\"provider\"\r\n\r\n"
    "groq\r\n";
  String partFileHdr = String("--") + boundary + "\r\n"
    "Content-Disposition: form-data; name=\"file\"; filename=\"esp32_rec.wav\"\r\n"
    "Content-Type: audio/wav\r\n\r\n";
  String closing = String("\r\n--") + boundary + "--\r\n";

  uint32_t contentLength = partLang.length() + partProv.length() + partFileHdr.length()
                         + TOTAL_WAV_BYTES + closing.length();

  WiFiClient client;
  client.setTimeout(HTTP_TIMEOUT_MS / 1000);
  Serial.printf("Connecting to http://%s:%d/api/transcribe (Content-Length=%u)...\n",
                BACKEND_HOST, BACKEND_PORT, static_cast<unsigned>(contentLength));

  if (!client.connect(BACKEND_HOST, BACKEND_PORT)) {
    Serial.println("ERROR: TCP connection to backend failed.");
    return;
  }

  // Send HTTP headers & multipart form fields without copying WAV buffer
  client.printf("POST /api/transcribe HTTP/1.1\r\n");
  client.printf("Host: %s:%d\r\n", BACKEND_HOST, BACKEND_PORT);
  client.printf("X-API-KEY: %s\r\n", DEVICE_API_KEY);
  client.printf("Content-Type: multipart/form-data; boundary=%s\r\n", boundary);
  client.printf("Content-Length: %u\r\n", static_cast<unsigned>(contentLength));
  client.print("Connection: close\r\n\r\n");

  client.print(partLang);
  client.print(partProv);
  client.print(partFileHdr);

  const size_t CHUNK_SZ = 4096;
  size_t sent = 0;
  while (sent < TOTAL_WAV_BYTES) {
    size_t n = min(CHUNK_SZ, static_cast<size_t>(TOTAL_WAV_BYTES - sent));
    size_t w = client.write(wavBuffer + sent, n);
    if (w == 0) {
      Serial.println("ERROR: Socket write failed while streaming WAV.");
      client.stop();
      return;
    }
    sent += w;
  }
  client.print(closing);
  client.flush();

  // Wait for HTTP response
  uint32_t waitStart = millis();
  while (client.connected() && !client.available()) {
    if ((millis() - waitStart) > HTTP_TIMEOUT_MS) {
      Serial.println("ERROR: Timed out waiting for /api/transcribe response.");
      client.stop();
      return;
    }
    delay(20);
  }

  String statusLine = client.readStringUntil('\n');
  statusLine.trim();
  int httpCode = 0;
  int sp1 = statusLine.indexOf(' ');
  if (sp1 > 0) httpCode = statusLine.substring(sp1 + 1).toInt();

  // Skip headers
  while (client.available() || client.connected()) {
    String hline = client.readStringUntil('\n');
    if (hline == "\r" || hline.length() == 0) break;
  }

  String body;
  uint32_t bodyStart = millis();
  while ((client.connected() || client.available()) && (millis() - bodyStart) < 5000) {
    while (client.available()) {
      body += static_cast<char>(client.read());
    }
    delay(10);
  }
  client.stop();

  Serial.printf("HTTP Status: %d\n", httpCode);
  if (httpCode == 200) {
    Serial.printf("Provider : %s\n", extractJsonField(body, "provider").c_str());
    Serial.printf("Model    : %s\n", extractJsonField(body, "model").c_str());
    Serial.printf("Language : %s\n", extractJsonField(body, "language").c_str());
    Serial.printf("Text     : %s\n", extractJsonField(body, "text").c_str());
  } else {
    Serial.printf("Error Body: %s\n", body.c_str());
  }
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println();
  Serial.println("=== GNDEC Assistant — Stage C3.4 Mic Record + /api/transcribe Test ===");

  if (!HAS_LOCAL_SECRETS || strlen(WIFI_SSID) == 0) {
    Serial.println("ERROR: secrets.h missing or WIFI_SSID empty.");
    return;
  }

  if (!psramFound()) {
    Serial.println("ERROR: PSRAM not detected! Enable OPI PSRAM in Arduino IDE.");
    return;
  }

  wavBuffer = static_cast<uint8_t *>(ps_malloc(TOTAL_WAV_BYTES));
  if (!wavBuffer) {
    Serial.printf("ERROR: ps_malloc(%u) failed!\n", static_cast<unsigned>(TOTAL_WAV_BYTES));
    return;
  }
  Serial.printf("PSRAM WAV buffer allocated: %u bytes (Free PSRAM: %u bytes)\n",
                static_cast<unsigned>(TOTAL_WAV_BYTES), ESP.getFreePsram());

  i2s.setPins(PIN_I2S_BCLK, PIN_I2S_WS, -1, PIN_I2S_DIN);
  if (!i2s.begin(I2S_MODE_STD, SAMPLE_RATE_HZ, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO, I2S_STD_SLOT_BOTH)) {
    Serial.printf("ERROR: I2S begin() failed (lastError=%d)\n", i2s.lastError());
    return;
  }
  i2sReady = true;

  ensureWiFi();
  Serial.println("Commands: 'e' = English, 'p' = Punjabi, 'a' = Auto, 'r' = Record now");
  Serial.println("READY: Send desired language command, then 'r' + Enter to record and upload.");
}

void loop() {
  if (Serial.available()) {
    char c = static_cast<char>(Serial.read());
    // Language selection commands
    if (c == 'e' || c == 'E') {
      currentLang = "en";
      currentLangLabel = "English (en)";
      Serial.printf("Language set to: %s\n", currentLangLabel.c_str());
    } else if (c == 'p' || c == 'P') {
      currentLang = "pa";
      currentLangLabel = "Punjabi (pa)";
      Serial.printf("Language set to: %s\n", currentLangLabel.c_str());
    } else if (c == 'a' || c == 'A') {
      currentLang = "auto";
      currentLangLabel = "Automatic (auto)";
      Serial.printf("Language set to: %s\n", currentLangLabel.c_str());
    } else if (c == 'r' || c == 'R') {
      while (Serial.available()) Serial.read(); // drain newline
      Serial.printf("Recording with language: %s\n", currentLangLabel.c_str());
      if (recordFourSeconds()) {
        uploadToTranscribe();
      }
      Serial.println("\nREADY: Send 'r' + Enter for another test.");
    }
  }

  // Show current language every 10 seconds in idle loop
  static uint32_t lastPrint = 0;
  if (millis() - lastPrint > 10000) {
    Serial.printf("(Language: %s)\n", currentLangLabel.c_str());
    lastPrint = millis();
  }

  delay(50);
}
