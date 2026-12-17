# HW-5 — Same-Network Recovery & ESP32-S3 End-to-End Hardware Verification Report

**Date:** 2026-12-10  
**Hardware:** ESP32-S3-N16R8 (`COM10`, MAC `ac:a7:04:e2:61:58`, 8 MB PSRAM) + INMP441 (`GPIO 4/5/6`) + MAX98357A (`GPIO 4/5/7`)  
**Wi-Fi Network:** `Cammy` (same 2.4 GHz LAN for both laptop and ESP32-S3)

---

## 1. Network & Backend Reconciliation
- **Laptop Wi-Fi IPv4 (`Cammy`):** `192.168.1.12` (subnet mask `255.255.255.0`, gateway `192.168.1.1`)
- **ESP32-S3 Wi-Fi IP (`Cammy`):** `192.168.1.16` (`RSSI=-72 dBm` to `-73 dBm`)
- **Backend Bind & Health Checks:** `uvicorn` listening on `0.0.0.0:8000` (`LISTENING 2260`):
  - `GET http://127.0.0.1:8000/health` -> `HTTP 200`
  - `GET http://192.168.1.12:8000/health` -> `HTTP 200`
  - ESP32 startup check (`Backend /health (192.168.1.12:8000)`) -> `HTTP 200`
- **Firmware Change Required:** `BACKEND_HOST` in `hardware/esp32s3_voice_stage2/secrets.h` was updated from `192.168.18.10` back to `192.168.1.12` (backed up first to `data/backups/pre_hw5_20261210_195756/`). No other files changed.
- **Compilation & Upload (`COM10`):**
  - `arduino-cli compile --fqbn "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,UploadSpeed=115200"` -> `961,522` bytes flash (`73%`), `46,248` bytes RAM (`14%`).
  - `esptool v5.1.0` flashed `961,664` bytes (`620,149` compressed) cleanly to `COM10`, hash verified, hard reset via RTS.

---

## 2. End-to-End Physical Wireless Conversation Results (Physical `BOOT` Button `GPIO 0`, `lang=auto`)

All conversations below were initiated wirelessly by pressing the physical **BOOT (`GPIO 0`)** button (zero USB Serial typing, zero board resets between questions):

| # | Query / Prompt Style | Mic Capture (INMP441) | STT (`/api/transcribe`) | RAG (`/api/ask`) | TTS & Speaker (`MAX98357A`) | Audio Quality (User Confirmed) | Post-Cycle Memory |
|---|---|---|---|---|---|---|---|
| **1a** | English press #1 (20:02:00) | `96,044` B (`RMS=9120`, `Peak=31848`) | `HTTP 200` (`gemini/auto`: `"Who is principal? Who is"`) | `HTTP -2` (0 B, stale connection recovery) | Skipped cleanly | Clean failure recovery (no crash/reboot) | Idle preserved |
| **1b** | English: *"Who is the principal?"* (20:02:47) | `96,044` B (`RMS=21557`, `Peak=32768`) | `HTTP 200` (`gemini/auto`, ~3s, 21 chars) | `HTTP 200` (`15,567` B parsed via Filter -> `367` chars, ~3s) | `HTTP 200`, `1,596,080` B WAV (`en-IN`), `Played 1,588,320 B` (~33s) | Answer came cleanly | `Heap=260952`, `PSRAM=8277092` |
| **2** | Gurmukhi: *"ਗੁਰੂ ਨਾਨਕ ਦੇਵ ਇੰਜੀਨੀਅਰਿੰਗ ਕਾਲਜ ਦਾ ਪ੍ਰਿੰਸੀਪਲ ਕੌਣ"* (20:04:50) | `96,044` B (`RMS=11666`, `Peak=32768`) | `HTTP 200` (`gemini/auto`, ~3s, 47 chars) | `HTTP 200` (`15,611` B parsed -> `1,476` chars, ~2s) | `HTTP 200`, `2,272,400` B WAV (`pa-IN`), `Played 2,264,640 B` (~47s) | Answer came, sound good | `Heap=259368`, `PSRAM=8277080` |
| **3a** | Unintended soft capture (`"GNDU ਵਿੱਚ ਐਡਮਿਸ਼ਨ"`, 20:06:54) | `96,044` B (`RMS=3751`, `Peak=30071`) | `HTTP 200` (`gemini/auto`, ~3s, 17 chars) | `HTTP 200` (`505` B -> `214` chars out-of-scope GNDU guard) | `HTTP 200`, `576,560` B WAV (`en-IN`), `Played 568,800 B` (~12s) | Validated OOD refusal + TTS | `Heap=260712`, `PSRAM=8277080` |
| **3b** | Punjabi Admissions: *"GNDEC ਵਿੱਚ ਐਡਮਿਸ਼ਨ ਕਿਵੇਂ ਲਈਏ?"* (20:08:25) | `96,044` B (`RMS=6271`, `Peak=28928`) | `HTTP 200` (`gemini/auto`, ~3s, 29 chars) | `HTTP 200` (`18,740` B parsed -> `2,669` chars, ~5s) | `HTTP 200`, `2,494,640` B WAV (`pa-IN`), `Played 2,486,880 B` (~52s) | Answer came, sound good | `Heap=258232`, `PSRAM=8277080` |
| **4** | Mixed / PMS Scholarship: *"GNDEC ਵਿੱਚ ਪੀਐਮਐਸ"* (20:12:22) | `96,044` B (`RMS=5021`, `Peak=30840`) | `HTTP 200` (`gemini/auto`, ~2s, 20 chars) | `HTTP 200` (`18,283` B parsed -> `2,589` chars, ~4s) | `HTTP 200`, `2,904,080` B WAV (`pa-IN`), `Played 2,896,320 B` (~60s) | Answer came, sound good | `Heap=258288`, `PSRAM=8276988` |

---

## 3. Reliability, Memory & Observations
- **PSRAM Stability:** Across 5 full playback cycles streaming `9.84 MB` of WAV audio (`1.60 MB` + `2.27 MB` + `0.58 MB` + `2.49 MB` + `2.90 MB`), free PSRAM moved from `8,277,048` B at boot to `8,276,988` B after Cycle 5 (`-60 B` total delta — **zero memory leaks**).
- **JSON Handling Verified:** `ArduinoJson` 7.4.2 `DeserializationOption::Filter` parsed `15.5–18.7 KB` `/api/ask` responses cleanly, and dynamic `JsonDocument` in `callTTS()` serialized up to `2,669`-char answers cleanly without truncation.
- **I2S Mode Switching Verified:** Switched reliably RX -> TX -> RX 5 consecutive times without board resets.
- **Notes / Minor Observations:**
  1. Press `1a` hit a one-off `HTTP -2` (`HTTPC_ERROR_SEND_HEADER_FAILED`) right after boot before recovering cleanly on press `1b`; subsequent 4 conversations all succeeded on first try (`100%` across `1b`, `2`, `3a`, `3b`, `4`).
  2. In `auto` mode, `gemini-3.5-transcribe` defaults Punjabi speech to Gurmukhi script (`GNDEC ਵਿੱਚ ਐਡਮਿਸ਼ਨ ਕਿਵੇਂ ਲਈਏ?`, `ਜੀਐਨਡੀਸੀ ਵਿੱਚ ਪੀਐਮਐਸ`), and `gemini-3.8-flash-tts` speaks natural Punjabi (`pa-IN`). Explicit `pa-latn` Roman-script STT mode via `'l'` serial toggle was not tested separately on hardware in `auto` mode.
  3. Because `RECORD_SEC = 3`, users should speak concisely within the 3-second recording window immediately after pressing **BOOT (`GPIO 0`)**.

---

## 4. Final Hardware Readiness Decision

**READY FOR HARDWARE DEMONSTRATION** — End-to-end wireless voice conversations (BOOT button -> INMP441 -> Wi-Fi -> `/api/transcribe` -> `/api/ask` -> `/api/tts` -> MAX98357A speaker -> return to I2S RX) are physically verified working in English, Punjabi, mixed queries, and out-of-domain refusal.
