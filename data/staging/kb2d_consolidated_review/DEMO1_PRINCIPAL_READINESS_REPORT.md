# DEMO-1 — GNDEC AI College Assistant: Principal Demonstration Readiness Report

**Date:** 2026-12-10  
**Mode:** Strict Read-Only Readiness Audit  
**Evidence Sources:** Current workspace inspection, KB-4G live browser report (`KB4G_LIVE_VERIFICATION_REPORT.md`), KB-5 readiness audit (`KB5_DEMO_READINESS_AUDIT_REPORT.md`), and HW-5 physical hardware report (`HW5_END_TO_END_HARDWARE_REPORT.md`).

---

## 1. Executive Readiness Decision

**Recommendation: READY FOR PRINCIPAL DEMONSTRATION (WITH MINOR OPERATIONAL LIMITATIONS)**

- **Web / Browser Assistant (`VERIFIED`):** English, Punjabi Gurmukhi, Roman Punjabi, SourceCards, honest out-of-domain refusal, and cloud TTS playback are verified end-to-end (`12/13` PASS, `1/13` PARTIAL, `0` FAIL in KB-4G; `25/26` non-rate-limited PASS across KB-4G + KB-5 API checks).
- **ESP32-S3 Wireless Voice Hardware (`VERIFIED` for English, Gurmukhi Punjabi, mixed Punjabi-English, and OOD refusal):** Physical `BOOT` button (`GPIO 0`) -> INMP441 mic -> Wi-Fi (`Cammy`) -> `/api/transcribe` -> `/api/ask` -> `/api/tts` -> MAX98357A speaker -> return to I2S RX passed 5 consecutive wireless cycles in HW-5 with zero PSRAM leaks (`-60 B` delta across `9.84 MB` streamed audio).
- **Key Operational Caveats:**
  1. **Laptop & ESP32 must share the `Cammy` 2.4 GHz Wi-Fi network** with laptop IP `192.168.1.12` (or update `BACKEND_HOST` in `secrets.h` if DHCP changes).
  2. **Pace demo questions `5–8s` apart** to avoid Groq upstream `429`/`503` cooldowns.
  3. **Speak concisely within the `3-second` ESP32 recording window** (`RECORD_SEC = 3`).
  4. **Roman Punjabi STT on physical ESP32 hardware (`pa-latn`) is `NOT VERIFIED`** separately (use the Web UI for Roman Punjabi, or Gurmukhi/English/Mixed on the ESP32 in `auto` mode).

---

## 2. Verified Architecture

| Layer | Verified Current Component | Status |
|---|---|---|
| **Frontend** | React `^19.2.0` + Vite `^7.2.4` + Tailwind CSS `^4.1.17` (`support_ui/`, port `5173`) | `VERIFIED` |
| **Backend** | FastAPI (`backend.app:app`, `uvicorn` on `0.0.0.0:8000`) | `VERIFIED` |
| **Knowledge Storage** | SQLite `data/gndec_assistant.db` (`360` docs, `510` chunks, `510` embeddings) + FAISS `data/sample_index/phase4b_sample.faiss` (`510 × 1024`) + manifest (`510` chunk IDs) | `VERIFIED` |
| **Embeddings & Retrieval** | Cloudflare Workers AI `@cf/qwen/qwen3-embedding-0.6b` (`1024` dim) + Hybrid FAISS + BM25 + RRF (`backend/retriever_runtime.py`) | `VERIFIED` |
| **LLM & Failover** | `GROQ` `qwen/qwen3.8-27b`, failover tuple `('qwen/qwen3.8-27b', 'openai/gpt-oss-120b', 'openai/gpt-oss-20b')`, `llm_max_tokens=1024` | `VERIFIED` |
| **Speech-to-Text (STT)** | `POST /api/transcribe`: Groq `whisper-large-v3` + Gemini `gemini-3.5-transcribe` (`auto` mode prefers `gemini` for `auto`/Punjabi and `groq` for `en`, `30s` timeout) | `VERIFIED` |
| **Text-to-Speech (TTS)** | `POST /api/tts`: Gemini `gemini-3.8-flash-tts` (`Kore` voice, 24 kHz mono 16-bit PCM WAV, 3-key fallback, `60s` timeout) | `VERIFIED` |
| **ESP32-S3 Hardware** | ESP32-S3-N16R8 (`COM10`, 8 MB PSRAM) + INMP441 (`BCLK=4, WS=5, DIN=6`) + MAX98357A (`BCLK=4, WS=5, DOUT=7`) + `BOOT` (`GPIO 0`) | `VERIFIED` |
| **Network (Demo LAN)** | Both laptop (`192.168.1.12`) and ESP32-S3 (`192.168.1.16`) on 2.4 GHz `Cammy` Wi-Fi with internet access | `VERIFIED` |

---

## 3. Exact Startup Procedure (Windows Laptop)

1. **Network Pre-Check:** Connect the laptop to **Cammy** Wi-Fi and run `ipconfig` to confirm Wi-Fi IPv4 is `192.168.1.12` (ESP32 `secrets.h` has `BACKEND_HOST "192.168.1.12"`). *(If DHCP assigns a different IP, either reserve `192.168.1.12` or update `BACKEND_HOST` and re-flash.)*
2. **Required `.env` Variable Names (must be present, never printed):**
   - `API_KEY`, `SESSION_SECRET`, `FRONTEND_URLS`, `HOST`, `PORT`, `ACTIVE_INDEX_MODE`, `SQLITE_DB_PATH`
   - `MODEL_PROVIDER`, `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_MODEL_PRIORITY`, `LLM_MAX_TOKENS`
   - `EMBEDDING_PROVIDER`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_EMBEDDING_MODEL`, `CLOUDFLARE_EMBEDDING_DIMENSION`
   - `GEMINI_API_KEY`, `GEMINI_TTS_BACKUP_API_KEY`
3. **Start Backend (from project root):**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
   ```
4. **Start Frontend (from `support_ui/`):**
   ```powershell
   npm run dev -- --host 127.0.0.1 --port 5173
   ```
5. **Verify Health Before Calling the Principal:**
   - `http://127.0.0.1:8000/health` -> `200 OK`
   - `http://192.168.1.12:8000/health` -> `200 OK`
   - `http://127.0.0.1:5173/` -> `200 OK` (chat UI loads cleanly)
   - Power ESP32-S3 (close Serial Monitor or observe `Backend /health (192.168.1.12:8000) -> HTTP 200`).
6. **Failure Identification:** Backend errors appear in the Uvicorn terminal (`401`/`429`/`503`/import errors); frontend errors appear in Vite terminal or browser DevTools Console; ESP32 errors appear at `115200` baud on `COM10`.

---

## 4. Principal Demonstration Script (12 Questions)

*Keep `5–8s` between questions. For ESP32 questions, press **BOOT** once and speak clearly within **3 seconds**.*

| # | Topic | Suggested Wording | Language | Capability Demonstrated | Evidence to Check in Answer | Best Mode | Status |
|---:|---|---|---|---|---|---|---|
| **1** | Current Principal | *"Who is the principal of GNDEC?"* | English | Grounded admin lookup + zero internal ID leakage | `Dr. Sehijpal Singh` (`Khangura`), `principal@gndec.ac.in`, `0161-5064501/500`, `[1]` official card | **ESP32 or Web UI** | `VERIFIED` |
| **2** | Faculty / HOD | *"Who is the HOD of CSE at GNDEC?"* | English | Department leadership + clean contact info | `Dr. Kiran Jyoti`, `cse@gndec.ac.in`, `0161-5064547 / 5064551` | **Web UI** | `VERIFIED` |
| **3** | Admissions Process | *"What is the admission process for B.Tech first year at GNDEC?"* | English | Multi-quota & counselling knowledge | JEE Main, IKGPTU + Spot/Direct counselling, 85% Punjab (70% rural / 30% urban), 50% Sikh minority (SRE), 15% All-India; **2026 dates marked historical, 2027–28 unverified** | **Web UI** | `VERIFIED` |
| **4** | Fee Structure | *"B.Tech first semester di fee kinni hai?"* | Roman Punjabi | Conflict preservation without false arithmetic | Distinguishes `IB26.pdf` (`Rs. 67,929`) vs undated `Fee_Structure.php` (`Rs. 68,429`), hostel separate | **Web UI** | `VERIFIED` |
| **5** | PMS Scholarship | *"GNDEC vich PMS scholarship eligibility ki hai?"* | Mixed PA-EN | Multilingual KB-4F retrieval + PMS rules | SC Punjab residency, `<= ₹2.50 lakh` family income, PMS vs General fee note *(note: `auto` STT transcribes as Gurmukhi)* | **ESP32 or Web UI** | `VERIFIED` |
| **6** | Library Timings | *"What are the library timings?"* | English | Honest conflict reporting + TTS Listen demo | Both `IB26.pdf` (`8–8` / `9–5`) and `library.gndec.ac.in` (`7:30–6` / `10–4`) + `librarian@gndec.ac.in` | **Web UI (+ Listen)** | `VERIFIED` |
| **7** | Hostel Facilities | *"What facilities are available in GNDEC hostels?"* | English | Campus living & amenities grounding | 4 hostels (Hostel 1, 2, 4, 5), Wi-Fi, washing machines, mess, CCTV, ambulance | **Web UI** | `VERIFIED` |
| **8** | Sports Facilities | *"What sports facilities are available at GNDEC?"* | English | Current vs archived data separation | Sports Complex, Boys/Girls Gyms, Billiards, Table Tennis, 10m Shooting *(Flag: 2017 sports fees/timings doc is `archived` — must not be shown as current)* | **Web UI** | `PARTIALLY VERIFIED` *(KB `current` doc inspected; not in KB-4G/5 live run)* |
| **9** | Student Support | *"Is there a medical dispensary or ambulance at GNDEC?"* | English | Student welfare & campus medical support | On-campus Dispensary with doctor & pharmacist + ambulance (`IB26.pdf p.9`) | **Web UI** | `PARTIALLY VERIFIED` *(KB `current` doc inspected; not in KB-4G/5 live run)* |
| **10** | Punjabi Gurmukhi | *"ਗੁਰੂ ਨਾਨਕ ਦੇਵ ਇੰਜੀਨੀਅਰਿੰਗ ਕਾਲਜ ਦਾ ਪ੍ਰਿੰਸੀਪਲ ਕੌਣ ਹੈ?"* | Gurmukhi PA | Native Punjabi STT, RAG & `pa-IN` TTS | Grounded Gurmukhi answer + natural Punjabi speech output | **ESP32 or Web UI** | `VERIFIED` |
| **11** | Roman Punjabi | *"GNDEC 2027-28 admission kadon start honge?"* | Roman Punjabi | Roman Punjabi detection + future-date honesty | Natural Roman Punjabi refusal to invent 2027–28 dates; cites historical 2026 schedule | **Web UI** *(NOT ESP32)* | `VERIFIED` (Web) / `NOT VERIFIED` (ESP32) |
| **12** | Out-of-Domain | *"What is the canteen price of samosa at GNDEC?"* | English | Guardrail / hallucination prevention | Honest abstention stating price is not in official GNDEC records | **Web UI or ESP32** | `VERIFIED` |

---

## 5. Hardware Checklist (ESP32-S3-N16R8 on `COM10`)

- **Board & Port:** ESP32-S3-N16R8 (8 MB OPI PSRAM), `COM10`, `esp32s3_voice_stage2.ino` flashed (`HW-5`). -> `VERIFIED`
- **Wiring Preserved:** INMP441 (`BCLK=GPIO4`, `WS=GPIO5`, `SD=GPIO6`), MAX98357A (`BCLK=GPIO4`, `WS=GPIO5`, `DIN=GPIO7`). -> `VERIFIED`
- **Network & Startup Check:** Both laptop (`192.168.1.12`) and ESP32 (`192.168.1.16`) on **Cammy** 2.4 GHz; `Backend /health (192.168.1.12:8000) -> HTTP 200` on boot. -> `VERIFIED`
- **Trigger & Recording:** Press **BOOT (`GPIO 0`)** once per question; speak within the **3-second** recording window (`96,044` B WAV). -> `VERIFIED`
- **Speaker Playback & I2S Recovery:** Plays 24 kHz mono WAV via MAX98357A and automatically restores I2S RX mode (`FreePSRAM ~8.28 MB`). -> `VERIFIED`
- **Demo-Day Repeat Checks (Before Principal Arrives):**
  1. Power-cycle/reset ESP32 and run **1 quick English test** (`"Who is the principal?"`) to clear any post-boot stale connection and verify room speaker volume.
  2. Confirm **zero** `HTTP -2` on the live demo run; if the first post-boot press hits `HTTP -2`, press **BOOT** once more (`HW-5` proved the second attempt recovers cleanly).

---

## 6. Known Limitations and Risks

1. **Initial Post-Boot `HTTP -2` (`VERIFIED` in HW-5):** Press `1a` right after boot hit `HTTP -2` (`HTTPC_ERROR_SEND_HEADER_FAILED`) once before press `1b` and all 4 subsequent cycles succeeded (`5/5`).
2. **Groq Upstream Rate-Limit / Cooldown (`VERIFIED` in KB-4G & KB-5):** Rapid consecutive queries (`~3.5s` apart) triggered `HTTP 429` (`D15`) and `HTTP 503` cooldown (`D16–D18`) before recovering at `D21`.
3. **3-Second ESP32 Recording Window (`VERIFIED`):** `RECORD_SEC = 3` requires concise spoken questions immediately after pressing `BOOT`.
4. **Roman Punjabi on Physical ESP32 (`NOT VERIFIED`):** In `auto` mode, spoken Punjabi transcribes as Gurmukhi; explicit `pa-latn` Roman-script hardware STT has not been physically tested.
5. **Browser Live Microphone STT (`NOT VERIFIED`):** Web `/api/tts` is verified live (`HTTP 200`), but live browser `MediaRecorder` mic STT was not tested with human speech in KB-5.
6. **Knowledge Conflicts & Stale Data (`VERIFIED`):** Official conflicts (`IB26` ₹67,929 vs `Fee_Structure.php` ₹68,429; Library `8–8` vs `7:30–6`; PMS portal `Dr. Ambedkar` vs `NSP`; SHDF-SES `₹30,000` vs `₹36,000`), `2027–28` unverified admission dates, `3` `dynamic_unverified` legacy web snippets, and `2017` archived sports fees (`is_archived=1`) are preserved transparently.
7. **External Dependencies (`VERIFIED`):** Requires live internet for Cloudflare Qwen embeddings, Groq LLM/Whisper, Gemini STT/TTS, and external ERP logo (`Chat.jsx` uses `erp.gndec.ac.in/files/gnelogo.png`).
8. **Minor UI/LLM Polish Items (`VERIFIED`):** `R3` occasional Hindi pronouns (`Unki`/`Unka`), `SourceCard` showing raw `.json` filenames / `ID:` when no URL exists, non-clickable `[1]` inline citations, missing `Noto Sans Gurmukhi` webfont, and hidden sidebar on `<768px` mobile screens.

---

## 7. Demo-Day Troubleshooting Guide

| Issue | Safe Diagnostic Step | Simplest Recovery Action |
|---|---|---|
| **Frontend does not open (`5173`)** | Check Vite terminal (`support_ui/`) | Run `npm run dev -- --host 127.0.0.1 --port 5173` inside `support_ui/` and hard-refresh browser |
| **Backend does not start (`8000`)** | Check Uvicorn terminal for missing `.venv` or `.env` vars | Start from project root using `.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 0.0.0.0 --port 8000` |
| **Backend `/health` fails** | Test `http://127.0.0.1:8000/health` vs `http://192.168.1.12:8000/health` | Restart Uvicorn bound to `--host 0.0.0.0 --port 8000` |
| **ESP32 cannot connect to backend** | Run `ipconfig` on laptop; check if laptop is on `Cammy` (`192.168.1.12`) | Reconnect laptop to `Cammy`; if IP changed from `192.168.1.12`, update `BACKEND_HOST` in `secrets.h` & re-flash |
| **Mic does not capture speech** | Observe `RMS` / `Peak` on `COM10` (`115200` baud) | Speak closer to INMP441 within 3s after `BOOT` press; check `3.3V/GND/GPIO4/5/6` jumper seating |
| **STT returns wrong text** | Check `Transcription (...)` in `COM10` or browser preview box | Speak a shorter 3s phrase on ESP32, or edit transcription in Web UI before sending |
| **Answer delayed or `429`/`503`** | Check backend log for Groq cooldown | Wait `20–60s` for Groq cooldown to clear, then ask once more; space questions `5–8s` apart |
| **Speaker does not play audio** | Check `COM10` for `Played ... bytes`; check Web UI `Listen` button | Verify MAX98357A `VIN/GND/GPIO4/5/7` and speaker wire; fall back to Web UI `Listen` button |
| **Wi-Fi disconnects** | Check `WiFi connected!` in `COM10` and laptop Wi-Fi icon | Firmware retries every `5s` automatically; if router restarted, wait `10s` or press ESP32 `RST` |

---

## 8. Final Go / No-Go Checklist

- [x] **GO:** Backend running on `0.0.0.0:8000` (`http://127.0.0.1:8000/health` & `http://192.168.1.12:8000/health` -> `200`). (`VERIFIED`)
- [x] **GO:** Frontend running on `http://127.0.0.1:5173/` -> `200`. (`VERIFIED`)
- [x] **GO:** Active KB intact (`360` docs, `510` chunks, `510 × 1024` FAISS). (`VERIFIED`)
- [x] **GO:** Laptop and ESP32-S3 both connected to `Cammy` (`192.168.1.12` / `192.168.1.16`). (`VERIFIED`)
- [ ] **DEMO-DAY PRE-CHECK:** Run 1 warm-up English voice question on ESP32-S3 (`BOOT` button) and 1 browser mic check (if demonstrating browser mic) 5 minutes before the principal arrives. (`NOT VERIFIED` for demo-day room)

---

## 9. Recommended Next Steps (Ordered by Priority)

1. **Before the Principal Demo (Operational, Zero Code Changes):** Run 1 warm-up question on the ESP32-S3 right before the meeting (clears any first-boot `HTTP -2`), keep `5–8s` pacing between questions, and use the Web UI for Roman Punjabi (`Q11`) and multi-conflict tables.
2. **Post-Demo Firmware Polish (Optional):** Isolate `checkBackendHealth()` in its own local `WiFiClient` / `HTTPClient` (eliminating the one-off post-boot `HTTP -2`), consider a `4–5s` recording window (`RECORD_SEC`), and test explicit `pa-latn` STT on hardware.
3. **Post-Demo UI Polish (Optional):** Switch `Chat.jsx` logo to local `/gne_logo.png`, hide raw `.json` filenames and model names (`gemini-3.8-flash-tts`), add `Noto Sans Gurmukhi` webfont, and add a mobile sidebar drawer.
