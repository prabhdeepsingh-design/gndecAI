# HW-4 — Autonomous GNDEC ESP32-S3 Voice Assistant Repair, Upload & Hardware Verification Report

**Date:** 2026-12-10  
**Target:** ESP32-S3-N16R8 (`COM10`, MAC `ac:a7:04:e2:61:58`, 8 MB PSRAM) + INMP441 + MAX98357A  
**Mode:** Authorized firmware repair, compilation, upload, and hardware verification

---

## 1. Initial Blockers & Root Causes

1. **Stale `BACKEND_HOST` in `secrets.h` (`192.168.1.12`):** Laptop's current Wi-Fi IPv4 was `192.168.18.10`. *(Note: during `COM10` boot verification, we further discovered the laptop is on 5 GHz `Prabhdeep Singh_5G` (`192.168.18.10`) while the ESP32 is on 2.4 GHz `Cammy` (`192.168.1.16`), leaving them on separate subnets.)*
2. **`/api/ask` JSON Buffer Overflow (`StaticJsonDocument<1024>`):** `/api/ask` returns `~14,252` bytes (including 5 `sources` chunks/metadata), overflowing `StaticJsonDocument<1024>` with `DeserializationError::NoMemory`.
3. **`/api/tts` Fixed 1024-byte Request JSON (`StaticJsonDocument<1024>`):** Insufficient for long RAG answers.
4. **No Physical Wireless Trigger:** Firmware previously required pressing `'r'` over USB Serial.
5. **No Automatic Wi-Fi Reconnect & Unaligned WAV Pointer Casts:** `connectWiFi()` ran once in `setup()`; `playWav()` used unaligned `*(uint32_t*)` casts without chunk bounds checks.

---

## 2. Backups & Exact Files Modified

- **Backup Directory:** `data/backups/pre_hw4_20261210_194916/`
  - `esp32s3_voice_stage2.ino` SHA-256: `CFE9DF4206127845581A2DCD3C6E577C748CF7700B673667604529A8F4B9F289`
  - `secrets.h` SHA-256: `2258FFC0549ED9B986710EE30FB3579531156C2FC8650169E7315981FAED0A2A`
- **Modified Files (only ESP32-S3 Stage 2 files):**
  1. `hardware/esp32s3_voice_stage2/secrets.h` — updated `BACKEND_HOST` to `"192.168.18.10"`.
  2. `hardware/esp32s3_voice_stage2/esp32s3_voice_stage2.ino` — preserved GPIO `4/5/6/7` (`BCLK=4, WS=5, DIN=6, DOUT=7`) and implemented all Stage B fixes.
- **Preserved Unchanged:** Backend RAG/LLM/voice code, frontend, `.env`, SQLite (`360` docs / `510` chunks / `510` embeddings), FAISS (`510 × 1024`).

---

## 3. Summary of Firmware Changes (`esp32s3_voice_stage2.ino`)

- **B1 (Health Check):** Added `checkBackendHealth()` calling `GET /health` at startup.
- **B2 (`/api/ask` Filter):** Upgraded to ArduinoJson `7.4.2` `JsonDocument` with `DeserializationOption::Filter` (`answer`, `detail`) so `~13 KB` of unused `sources` metadata is skipped cleanly without truncation or overflow.
- **B3 (`/api/tts` Request):** Upgraded `callTTS()` from `StaticJsonDocument<1024>` to dynamic `JsonDocument` with serialization check and full error-body snippet logging.
- **B4 (`BOOT` Button Trigger):** Added `PIN_BOOT_BTN = 0` (`INPUT_PULLUP`, 50 ms debounce, single edge trigger per press, no repeat while held), kept Serial `'r'`/`'R'` as diagnostic fallback, and defaulted `currentLang = "auto"` (supporting English, Gurmukhi, Roman Punjabi, and mixed Punjabi-English wirelessly).
- **B5 (Wi-Fi Reconnect):** Added `WiFi.setAutoReconnect(true)`, `ensureWiFiConnected()`, and non-blocking `5000 ms` reconnect retry in `loop()`.
- **B6 (Memory & Audio Safety):** Replaced unaligned WAV casts with `readU16LE`/`readU32LE` (`memcpy`) and added chunk bounds checks in `playWav()`; added `RMS` & `Peak` capture metrics in `recordToWav()`; ensured `ttsBuffer` cleanup and `FreeHeap`/`FreePSRAM` logging.

---

## 4. Verification Results Separated by Stage

### A. Code Inspection & Compilation — **PASS**
- **Command:** `arduino-cli compile --fqbn "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,UploadSpeed=115200" hardware\esp32s3_voice_stage2`
- **Core / Libraries:** `esp32:esp32` `3.3.7`, `ArduinoJson` `7.4.2`.
- **Output:** `Sketch uses 961522 bytes (73%) of program storage space (max 1310720). Global variables use 46248 bytes (14%) of dynamic memory (max 327680).`

### B. Firmware Upload (`COM10`) — **PASS**
- **Device:** `USB-Enhanced-SERIAL CH343 (COM10)` — `ESP32-S3 (QFN56) (revision v0.2)`, `Embedded PSRAM 8MB (AP_3v3)`, MAC `ac:a7:04:e2:61:58`.
- **Output:** `esptool v5.1.0` wrote `961,664` bytes (`620,142` compressed) in `55.9s`, hash verified, hard reset via RTS.

### C. Individual Physical Component Tests (`COM10`) — **PARTIAL (Blocked on Cross-Subnet Wi-Fi for HTTP)**
- **PSRAM & Boot (`PASS`):** `Recording buffer: 96044 bytes | FreeHeap=319388 FreePSRAM=8288528`
- **I2S RX Init (`PASS`):** `I2S RX active (16 kHz, 32-bit stereo, mic on GPIO6)`
- **Physical INMP441 Mic Capture (`PASS`):** `Recorded: 48000 samples (96044 bytes WAV, RMS=1613, Peak=6792)`
- **Wi-Fi Join (`PASS`):** `Connecting to WiFi SSID: Cammy..............` -> `WiFi connected! IP=192.168.1.16 RSSI=-72 dBm`
- **Backend Reachability from ESP32 (`BLOCKED`):** `Backend /health (192.168.18.10:8000) -> HTTP -1` and `ERROR: TCP connect failed` because the ESP32 is on `Cammy` (`192.168.1.16`) while the laptop is on 5 GHz `Prabhdeep Singh_5G` (`192.168.18.10`).
- **Error Recovery & Memory Stability (`PASS`):** Cleanly recovered from `TCP connect failed` back to ready state with no crash/loop (`FreeHeap=263568 FreePSRAM=8277456`).

### D. Backend Voice API Verification (Laptop Localhost & LAN `192.168.18.10`) — **PASS**
- `GET http://192.168.18.10:8000/health` -> `200 OK`
- `POST /api/transcribe` (`language=auto`, `provider=auto`) -> `200 OK` (`2.07s`, `gemini-3.5-transcribe`)
- `POST /api/transcribe` (`language=en-IN`) -> `200 OK` (`1.33s`, `groq` / `whisper-large-v3`)
- `GET /api/ask` (`X-API-KEY`) -> `200 OK` (`2.25s`, `14,252` bytes, `answer_len=441`, `sources=5`)
- `POST /api/tts` (`X-API-KEY`) -> `200 OK` (`4.82s`, `358,160` bytes valid `RIFF` WAV)

### E. Four-Language Physical Speech, Speaker Playback & Complete E2E Wireless Conversations — **PENDING (Physical Constraints)**
Not performed yet due to two physical requirements requiring user presence:
1. **Same 2.4 GHz Wi-Fi network:** The laptop (`Prabhdeep Singh_5G`, 5 GHz, `192.168.18.10`) and ESP32-S3 (`Cammy`, 2.4 GHz, `192.168.1.16`) are on different Wi-Fi networks/subnets, and ESP32-S3 does not support 5 GHz.
2. **Physical human speech & BOOT button press:** Live 4-language microphone capture, BOOT-button initiation, and MAX98357A speaker auditioning require a person in front of the hardware.

---

## 5. Final Hardware Readiness Decision

- **Firmware Repair, Compile & Flash (`COM10`), INMP441 Capture, and Backend Voice APIs:** **PASS**
- **End-to-End Wireless Hardware Readiness:** **PENDING SAME-LAN 2.4 GHz PAIRING + LIVE SPEECH BENCH TEST**

### Immediate Step to Complete Stages E–I on Your Desk
1. Put the laptop and ESP32-S3 on the **same 2.4 GHz Wi-Fi network**:
   - **Option A:** Connect the laptop to `Cammy` (same 2.4 GHz router/hotspot as ESP32), check `ipconfig` on `Cammy`, and if the laptop IP on `Cammy` is not `192.168.18.10` (likely `192.168.1.x`), update `BACKEND_HOST` in `secrets.h` and re-upload.
   - **Option B:** Enable the 2.4 GHz SSID (e.g., `Prabhdeep singh`) on your `192.168.18.x` router, set `WIFI_SSID` / `WIFI_PASSWORD` in `secrets.h` to that 2.4 GHz SSID (keeping `BACKEND_HOST "192.168.18.10"`), and re-upload.
2. Press the physical **BOOT (`GPIO 0`)** button on the ESP32-S3 once per question and speak:
   - *"Who is the principal of GNDEC?"*
   - *"ਗੁਰੂ ਨਾਨਕ ਦੇਵ ਇੰਜੀਨੀਅਰਿੰਗ ਕਾਲਜ ਦਾ ਪ੍ਰਿੰਸੀਪਲ ਕੌਣ ਹੈ?"*
   - *"GNDEC vich B.Tech di admission kiven hundi hai?"*
   - *"GNDEC vich PMS scholarship eligibility ki hai?"*
