# HW-2 — Existing GNDEC Voice Assistant Hardware Regression Report

**Date:** 2026-12-10  
**Target Hardware:** ESP32-S3-N16R8 (`COM10` detected) + INMP441 Mic + MAX98357A Amp  
**Mode:** Regression verification (no code, `.env`, index, or firmware modified)

---

## 1. Current Architecture & Configuration (Stage 1 — Verified by Code & DB Inspection)

- **Active Firmware:** `hardware/esp32s3_voice_stage2/esp32s3_voice_stage2.ino` + `secrets.h` (Arduino ESP32 Core 3.3.7, `<ESP_I2S.h>`, `WiFi`, `HTTPClient`, `ArduinoJson`).
- **GPIO Assignments & I2S Config:**
  - **INMP441 Mic (RX):** `PIN_BCLK=4`, `PIN_WS=5`, `PIN_DIN=6`, `16 kHz`, `32-bit` stereo shifted `>> 15` to `16-bit` mono PCM WAV (`96,044` bytes in PSRAM `wavBuffer`).
  - **MAX98357A Speaker (TX):** `PIN_BCLK=4`, `PIN_WS=5`, `PIN_DOUT=7`, `24 kHz`, `16-bit` mono PCM WAV (PSRAM `ttsBuffer < 5 MB`).
  - **I2S Switching:** `initRX()` and `initTX()` call `i2s.end()` before switching modes.
- **Backend & RAG Baseline:**
  - **SQLite (`data/gndec_assistant.db`):** `360` documents, `510` chunks, `510` embeddings.
  - **FAISS (`data/sample_index/phase4b_sample.faiss`):** `510 × 1024` (`@cf/qwen/qwen3-embedding-0.6b`).
  - **LLM:** `GROQ` (`qwen/qwen3.8-27b`, `max_tokens=1024`).
  - **Voice:** STT `whisper-large-v3` (Groq) + `gemini-3.5-transcribe` (Gemini); TTS `gemini-3.8-flash-tts`.
  - **Auth:** `API_KEY` (43 chars) and `SESSION_SECRET` (43 chars) configured; `secrets.h` `DEVICE_API_KEY` matches `.env` `API_KEY`.

---

## 2. Software & API Connectivity Results (Stage 2 — Verified Live)

| Check | Endpoint / Target | Result | Latency / Details |
|---|---|---|---|
| Local Health | `GET http://127.0.0.1:8000/health` | **PASS (200)** | Service up |
| Current LAN Wi-Fi Health | `GET http://192.168.18.10:8000/health` | **PASS (200)** | Reachable on current Wi-Fi IP (`192.168.18.10`) |
| Configured `secrets.h` Host | `GET http://192.168.1.12:8000/health` | **FAIL (Timeout)** | `secrets.h` `BACKEND_HOST` points to stale IP `192.168.1.12` |
| `/api/transcribe` (`X-API-KEY`) | `POST /api/transcribe` (0.5s 16 kHz mono WAV) | **PASS (200)** | `1.33s`, `provider=groq`, `model=whisper-large-v3` |
| `/api/ask` (`X-API-KEY`) | `GET /api/ask?phone=esp32&session_id=hw2_check&...` | **PASS (200)** | `2.25s`, `answer_len=441`, `sources=5`, **`payload_bytes=14,252`** |
| `/api/tts` (`X-API-KEY`) | `POST /api/tts?phone=esp32` | **PASS (200)** | `4.82s`, `358,160` bytes, valid `RIFF` WAV |

---

## 3. Firmware Compatibility & Blockers Found (Stage 3 — Verified by Code Inspection)

1. **BLOCKER 1 (Critical) — Stale `BACKEND_HOST` IP in `secrets.h`:**
   - `hardware/esp32s3_voice_stage2/secrets.h` configures `BACKEND_HOST "192.168.1.12"`, which times out, while the laptop's current Wi-Fi IPv4 address is `192.168.18.10` (`200 OK`).
2. **BLOCKER 2 (Critical) — `StaticJsonDocument<1024>` Overflow on `/api/ask` (`esp32s3_voice_stage2.ino:376`):**
   - `/api/ask` returns `~14,252` bytes (due to 5 rich `sources` objects + metadata), whereas `callAsk()` allocates `StaticJsonDocument<1024> doc;`. This will fail with `DeserializationError::NoMemory` (`JSON parse error: NoMemory`). Similarly, `callTTS()` (`line 392`) uses `StaticJsonDocument<1024> reqDoc;`, which overflows if `answer` exceeds ~950 bytes.
3. **BLOCKER 3 (Medium/Workflow) — USB Serial `'r'` Trigger Only (`esp32s3_voice_stage2.ino:483-502`):**
   - `loop()` only starts recording when `'r'`/`'R'` is received over USB Serial; there is no physical button (`GPIO 0` BOOT) or hands-free voice-activity trigger yet.
4. **Other Code Observations (Low/Medium):**
   - `arduino-cli` was not found in PATH during this check; `COM10` is present.
   - `connectWiFi()` runs only once in `setup()` (no auto-reconnect loop).

---

## 4. Physical Hardware & End-to-End Status (Stages 4–6)

- **Physical Microphone, Speaker, 4-Language E2E Conversations, and Reliability Loops:** **NOT PERFORMED / PENDING** because:
  1. Firmware upload is prohibited without explicit approval, and
  2. The currently flashed firmware cannot reach `192.168.18.10` (stale `192.168.1.12`) or parse the `14,252`-byte `/api/ask` JSON payload (`StaticJsonDocument<1024>`).

---

## 5. Proposed Minimal Fixes (Before Physical Testing)

1. **`hardware/esp32s3_voice_stage2/secrets.h`:** Update `BACKEND_HOST` to `"192.168.18.10"` (and verify `WIFI_SSID` matches the active demo router).
2. **`hardware/esp32s3_voice_stage2/esp32s3_voice_stage2.ino`:**
   - In `callAsk()`, use an ArduinoJson `DeserializationOption::Filter` (`filter["answer"] = true;`) with `DynamicJsonDocument doc(4096);` so large `sources` arrays are skipped cleanly without `NoMemory`.
   - In `callTTS()`, use `DynamicJsonDocument reqDoc(4096);`.
   - Optionally add `GPIO 0` (BOOT button) trigger in `loop()` alongside `'r'` so Stage 5 can run without pressing `'r'` over USB.

---

## 6. Final Readiness Decision

- **Backend Voice Pipeline (`/api/transcribe`, `/api/ask`, `/api/tts` with `X-API-KEY`):** **PASS** (verified live).
- **ESP32-S3 Hardware Integration:** **NOT READY — REQUIRES MINIMAL FIRMWARE/CONFIG UPDATE + RE-FLASH + BENCH TEST** for the 3 blockers above (`BACKEND_HOST`, `StaticJsonDocument<1024>`, and hands-free/button trigger).
