/*
 * Stage C3.2 — Standalone ESP32-S3-N16R8 Wi-Fi & Laptop Backend /health Diagnostic
 *
 * Core: Arduino ESP32 3.3.7 (WiFi.h + HTTPClient.h)
 * Before uploading: copy secrets.h.example -> secrets.h and set your Wi-Fi & laptop IPv4.
 * Do NOT modify esp32s3_inmp441_mic_test.ino or main project files.
 */

#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>

#if __has_include("secrets.h")
  #include "secrets.h"
  #define HAS_LOCAL_SECRETS 1
#else
  #define HAS_LOCAL_SECRETS 0
  #define WIFI_SSID     ""
  #define WIFI_PASSWORD ""
  #define BACKEND_HOST  "192.168.18.10"
  #define BACKEND_PORT  8000
#endif

static const uint32_t WIFI_CONNECT_TIMEOUT_MS = 20000;
static const uint32_t HTTP_TIMEOUT_MS         = 10000;

void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.printf("Connecting to Wi-Fi SSID: %s", WIFI_SSID);

  uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - start) < WIFI_CONNECT_TIMEOUT_MS) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("Wi-Fi CONNECTED!");
    Serial.printf("  ESP32 IP Address : %s\n", WiFi.localIP().toString().c_str());
    Serial.printf("  Signal (RSSI)    : %d dBm\n", WiFi.RSSI());
  } else {
    Serial.printf("ERROR: Wi-Fi connection failed (status=%d). Check SSID/password and 2.4 GHz band.\n",
                  static_cast<int>(WiFi.status()));
  }
}

void checkBackendHealth() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("SKIP /health: Wi-Fi not connected.");
    return;
  }

  String url = String("http://") + BACKEND_HOST + ":" + String(BACKEND_PORT) + "/health";
  Serial.printf("Sending HTTP GET -> %s\n", url.c_str());

  HTTPClient http;
  http.setTimeout(HTTP_TIMEOUT_MS);
  if (!http.begin(url)) {
    Serial.println("ERROR: HTTPClient.begin() failed (invalid URL).");
    return;
  }

  int code = http.GET();
  if (code > 0) {
    Serial.printf("HTTP Status: %d\n", code);
    String body = http.getString();
    Serial.println("Response Body:");
    Serial.println(body);
  } else {
    Serial.printf("ERROR: HTTP GET failed (code=%d: %s)\n", code, http.errorToString(code).c_str());
    Serial.println("  Check: (1) uvicorn bound to 0.0.0.0:8000, (2) Private Windows Firewall rule, (3) BACKEND_HOST IPv4.");
  }
  http.end();
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println();
  Serial.println("=== GNDEC Assistant — Stage C3.2 Wi-Fi & Backend /health Diagnostic ===");

  if (!HAS_LOCAL_SECRETS || strlen(WIFI_SSID) == 0) {
    Serial.println("ERROR: secrets.h missing or WIFI_SSID empty. Copy secrets.h.example to secrets.h.");
    return;
  }

  connectWiFi();
  checkBackendHealth();
}

void loop() {
  delay(15000);
  if (HAS_LOCAL_SECRETS && strlen(WIFI_SSID) > 0) {
    if (WiFi.status() != WL_CONNECTED) {
      Serial.println("Wi-Fi disconnected; reconnecting...");
      connectWiFi();
    }
    checkBackendHealth();
  }
}
